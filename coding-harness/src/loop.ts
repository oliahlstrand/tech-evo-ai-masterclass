import { exec, spawnSync } from "node:child_process";
import { appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import OpenAI from "openai";

type Message = OpenAI.Chat.Completions.ChatCompletionMessageParam;

type OpenRouterReasoningDelta = {
  reasoning?: string;
  reasoning_details?: unknown[];
};

const logFile = "conversation.jsonl";
const maxToolResultPreviewLength = 500;

const resumeNotice =
  "Resumed session: files and environment details may have changed. " +
  "Read files again and verify environment details before relying on earlier results.";

const conversation: Message[] = [];
const shouldResume = process.argv.includes("--resume");

let pendingResumeNotice = shouldResume;

const apiKey = process.env["OPENROUTER_API_KEY"];

if (!apiKey) {
  throw new Error("OPENROUTER_API_KEY is not set.");
}

const client = new OpenAI({
  baseURL: "https://openrouter.ai/api/v1",
  apiKey,
});

async function sendMessages(conversation: Message[]) {
  let printing = Promise.resolve();
  let reasoning = "";
  const reasoningDetails: unknown[] = [];

  const stream = client.chat.completions.stream({
    model: "deepseek/deepseek-v4-flash",
    max_tokens: 4000,
    messages: conversation,
    tools: toolDefinitions,
  });

  stream.on("content.delta", ({ delta }) => {
    printing = printing.then(async () => {
      for (const character of delta) {
        process.stdout.write(character);
        await delay(5);
      }
    });
  });

  stream.on("chunk", (chunk) => {
    const delta = chunk.choices[0]?.delta as OpenRouterReasoningDelta | undefined;
    reasoning += delta?.reasoning ?? "";
    reasoningDetails.push(...(delta?.reasoning_details ?? []));
  });

  const message = await stream.finalMessage();
  await printing;

  if (reasoning) {
    Object.assign(message, { reasoning });
  }

  if (reasoningDetails.length > 0) {
    Object.assign(message, { reasoning_details: reasoningDetails });
  }

  if (message.content) {
    process.stdout.write("\n");
  }

  return message;
}

const tools: Record<string, (input: any) => Promise<string>> = {
  read: ({ path }) => readFile(path, "utf8"),

  write: async ({ path, content }) => {
    await mkdir(dirname(path), { recursive: true });
    await writeFile(path, content, "utf8");

    return `write: wrote ${content.length} bytes to ${path}`;
  },

  edit: async ({ path, oldText, newText }) => {
    const content = await readFile(path, "utf8");
    await writeFile(path, content.replace(oldText, newText), "utf8");

    return `edit: updated ${path}`;
  },

  bash: ({ command }) =>
    new Promise((resolve) => {
      exec(command, (_error, stdout, stderr) => {
        resolve(`${stdout}${stderr}`.trim() || "(no output)");
      });
    }),
};

const toolDefinitions: OpenAI.Chat.Completions.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "read",
      description: "Read a file's contents.",
      parameters: {
        type: "object",
        properties: { path: { type: "string" } },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write",
      description: "Create or overwrite a file.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          content: { type: "string" },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "edit",
      description: "Replace exact text in a file.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          oldText: { type: "string" },
          newText: { type: "string" },
        },
        required: ["path", "oldText", "newText"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "bash",
      description: "Run a shell command.",
      parameters: {
        type: "object",
        properties: { command: { type: "string" } },
        required: ["command"],
      },
    },
  },
];

function formatToolResultForTerminal(result: string): string {
  if (result.length <= maxToolResultPreviewLength) {
    return result;
  }

  const preview = result.slice(0, maxToolResultPreviewLength);

  return `${preview}\n...[shortened; full result is in ${logFile}]`;
}

async function addMessage(message: Message): Promise<void> {
  conversation.push(message);
  await appendFile(logFile, `${JSON.stringify(message)}\n`, "utf8");
}

async function restoreSession(): Promise<void> {
  const savedLog = await readFile(logFile, "utf8");

  for (const line of savedLog.trimEnd().split("\n")) {
    const message: Message = JSON.parse(line);
    conversation.push(message);
  }
}

function isGitRepository(): boolean {
  return spawnSync("git", ["rev-parse", "--git-dir"]).status === 0;
}

function createSystemPrompt(): string {
  return `You are a coding assistant operating inside a coding agent harness. Help users inspect files, run commands, and modify code.

<cwd>
${process.cwd().replace(/\\/g, "/")}
</cwd>
<environment>
Date: ${new Date().toLocaleDateString("sv-SE")}
Operating system: ${process.platform}
Git repository: ${isGitRepository() ? "yes" : "no"}
</environment>
`;
}

async function runLoop(prompt: string): Promise<void> {
  await addMessage({
    role: "user",
    content: pendingResumeNotice
      ? `${resumeNotice}\n\n${prompt}`
      : prompt,
  });

  pendingResumeNotice = false;

  while (true) {
    const reply = await sendMessages(conversation);

    await addMessage(reply);

    if (!reply.tool_calls?.length) break;

    for (const call of reply.tool_calls) {
      let toolResult: string;

      try {
        if (call.type !== "function") {
          throw new Error("Unsupported tool type.");
        }

        const { name, arguments: args } = call.function;

        console.log(`Tool call: ${name}(${args})`);

        if (!Object.hasOwn(tools, name)) {
          throw new Error(`Unknown tool: ${name}`);
        }

        toolResult = await tools[name]!(JSON.parse(args));
      } catch (error) {
        const errorMessage =
          error instanceof Error ? error.message : String(error);

        toolResult = `Tool error: ${errorMessage}`;
      }

      await addMessage({
        role: "tool",
        tool_call_id: call.id,
        content: toolResult,
      });

      console.log(`Tool result:\n${formatToolResultForTerminal(toolResult)}`);
    }
  }
}

if (shouldResume) {
  await restoreSession();
  console.warn(resumeNotice);
} else {
  const systemPrompt = createSystemPrompt();

  await writeFile(logFile, "", "utf8");
  await addMessage({ role: "system", content: systemPrompt });
}

const instructions = await readFile("AGENTS.md", "utf8").catch(
  (error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return undefined;
    throw error;
  },
);

if (instructions !== undefined) {
  await addMessage({
    role: "system",
    content: `Project instructions:\n${instructions}`,
  });
}

process.stdin.setEncoding("utf8");
process.stdout.write("> ");

for await (const chunk of process.stdin as AsyncIterable<string>) {
  const prompt = chunk.trim();

  if (prompt) await runLoop(prompt);

  process.stdout.write("> ");
}