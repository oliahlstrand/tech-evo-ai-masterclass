import { exec, spawnSync } from "node:child_process";
import { appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

interface Message {
  role: "system" | "user" | "assistant";
  content: string;
}

async function sendMessages(conversation: Message[]) {
  const response = await fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${process.env["OPENROUTER_API_KEY"]!}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "deepseek/deepseek-v4-flash",
      max_tokens: 4000,
      messages: conversation,
    }),
  });

  const data = await response.json();
  return data.choices[0].message.content;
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

function extractToolCall(text: string): (() => Promise<string>) | null {
  for (const line of text.split("\n")) {
    const match = line.trim().match(/^tool:\s*(\w+)\((.*)\)$/);
    if (!match) continue;

    const toolName = match[1]!;
    const input = JSON.parse(match[2]!);

    if (!Object.hasOwn(tools, toolName)) {
      throw new Error(`Unknown tool: ${toolName}`);
    }

    return () => tools[toolName]!(input);
  }

  return null;
}

const logFile = "conversation.jsonl";
const maxToolResultLength = 500;
const conversation: Message[] = [];
const resumeNotice =
  "Resumed session: files and environment details may have changed. " +
  "Read files again and verify environment details before relying on earlier results.";
let resumed = process.argv.includes("--resume");

async function addMessage(message: Message): Promise<void> {
  conversation.push(message);
  await appendFile(logFile, `${JSON.stringify(message)}\n`, "utf8");
}

function shortenToolResult(result: string): string {
  if (result.length <= maxToolResultLength) return result;

  return `${result.slice(0, maxToolResultLength)}\n...[shortened; full result is in ${logFile}]`;
}

if (resumed) {
  const savedLog = await readFile(logFile, "utf8");

  if (!savedLog.endsWith("\n")) {
    throw new Error("Session log is empty or incomplete.");
  }

  for (const line of savedLog.slice(0, -1).split("\n")) {
    const message: unknown = JSON.parse(line);

    if (
      typeof message !== "object" ||
      message === null ||
      !("role" in message) ||
      !("content" in message) ||
      (message.role !== "system" &&
        message.role !== "user" &&
        message.role !== "assistant") ||
      typeof message.content !== "string"
    ) {
      throw new Error("Session log contains an invalid message.");
    }

    conversation.push({ role: message.role, content: message.content });
  }

  if (conversation[0]?.role !== "system") {
    throw new Error("Session log must start with a system message.");
  }

  console.warn(resumeNotice);
} else {
  const gitCheck = spawnSync("git", ["rev-parse", "--git-dir"], {
    encoding: "utf8",
    env: { ...process.env, LC_ALL: "C" },
  });

  if (gitCheck.error) throw gitCheck.error;

  if (
    gitCheck.status !== 0 &&
    !gitCheck.stderr.includes("not a git repository")
  ) {
    throw new Error(`Git check failed: ${gitCheck.stderr.trim()}`);
  }

  const systemPrompt = `You are a coding assistant operating inside a coding agent harness. Help users inspect files, run commands, and modify code.
<tools>
- read: Read a file's contents. Arguments: { "path": string }.
- write: Create or overwrite a file. Arguments: { "path": string, "content": string }.
- edit: Replace exact text in a file. oldText must appear exactly once. Arguments: { "path": string, "oldText": string, "newText": string }.
- bash: Run a shell command. Arguments: { "command": string, "timeout"?: number (ms) }.

When you want to use a tool, reply with exactly one line in the format:
tool: NAME({"arg": "value"})
Use compact single-line JSON with double quotes. After you receive a tool_result(...) message, continue the task. If no tool is needed, just respond normally with your answer.
</tools>

<cwd>
${process.cwd().replace(/\\/g, "/")}
</cwd>
<environment>
Date: ${new Date().toLocaleDateString("sv-SE")}
Operating system: ${process.platform}
Git repository: ${gitCheck.status === 0 ? "yes" : "no"}
</environment>
`;

  await writeFile(logFile, "", "utf8");
  await addMessage({ role: "system", content: systemPrompt });
}

async function runLoop(prompt: string): Promise<void> {
  await addMessage({
    role: "user",
    content: resumed ? `${resumeNotice}\n\n${prompt}` : prompt,
  });
  resumed = false;

  while (true) {
    const reply = await sendMessages(conversation);
    await addMessage({ role: "assistant", content: reply });
    console.log(reply);

    let toolResult: string;

    try {
      const toolCall = extractToolCall(reply);
      if (toolCall === null) break;

      toolResult = await toolCall();
    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : String(error);
      toolResult = `Tool error: ${errorMessage}`;
    }

    await addMessage({
      role: "user",
      content: `tool_result(${JSON.stringify(toolResult)})`,
    });
    console.log(`Tool result:\n${shortenToolResult(toolResult)}`);
  }
}

process.stdin.setEncoding("utf8");
process.stdout.write("> ");
for await (const chunk of process.stdin as AsyncIterable<string>) {
  const prompt = chunk.trim();
  if (prompt) await runLoop(prompt);

  process.stdout.write("> ");
}
