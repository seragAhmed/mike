import { describe, expect, it, vi } from "vitest";

import { stopNotice, streamAiSdk } from "../llm/aiSdk";
import { localModelToleranceMiddleware } from "../llm/localModelMiddleware";
import { config } from "../llm/__tests__/mockLanguageModel";

const TOOL = "mcp_search_trademarks";
const STOP = { unified: "stop", raw: "stop" } as const;
const LENGTH = { unified: "length", raw: "length" } as const;
const USAGE = { inputTokens: 1, outputTokens: 1, totalTokens: 2 };

// A generate_docx call the endpoint stopped writing at its output limit:
// inside the second of three sections, with no closing tag.
const CUT_OFF_CALL =
    'Drafting it now.\n<tool_call>\n{"name": "generate_docx", "arguments": {"title": "Engagement letter", "sections": [' +
    '{"heading": "Scope", "content": "The firm will advise on the acquisition."}, ' +
    '{"heading": "Fees", "content": "The fee is capped at 50';

/* eslint-disable @typescript-eslint/no-explicit-any */
type AnyPart = any;

function streamOf(parts: AnyPart[]) {
    return new ReadableStream<AnyPart>({
        start(controller) {
            for (const part of parts) controller.enqueue(part);
            controller.close();
        },
    });
}

async function collect(stream: ReadableStream<AnyPart>): Promise<AnyPart[]> {
    const parts: AnyPart[] = [];
    for await (const part of stream as any) parts.push(part);
    return parts;
}

function textParts(parts: AnyPart[]): string {
    return parts
        .filter((part) => part.type === "text-delta")
        .map((part) => part.delta)
        .join("");
}

function reasoningParts(parts: AnyPart[]): string {
    return parts
        .filter((part) => part.type === "reasoning-delta")
        .map((part) => part.delta)
        .join("");
}

async function runStream(
    deltas: string[],
    params: AnyPart = {},
    finishReason: AnyPart = STOP,
) {
    const middleware = localModelToleranceMiddleware();
    const doStream = vi.fn().mockResolvedValue({
        stream: streamOf([
            { type: "stream-start", warnings: [] },
            { type: "text-start", id: "t1" },
            ...deltas.map((delta) => ({
                type: "text-delta",
                id: "t1",
                delta,
            })),
            { type: "text-end", id: "t1" },
            { type: "finish", usage: USAGE, finishReason },
        ]),
    });
    const doGenerate = vi.fn();
    const result = await middleware.wrapStream!({
        doStream,
        doGenerate,
        params,
        model: {} as AnyPart,
    } as AnyPart);
    return { parts: await collect(result.stream), doStream, doGenerate };
}

describe("localModelToleranceMiddleware — streaming", () => {
    it("passes an ordinary answer through untouched", async () => {
        const { parts } = await runStream(["All ", "clear."]);
        expect(textParts(parts)).toBe("All clear.");
        expect(parts.some((part) => part.type === "tool-call")).toBe(false);
        expect(parts.at(-1)).toMatchObject({ finishReason: STOP });
    });

    it("routes think blocks to reasoning instead of visible text", async () => {
        const { parts } = await runStream([
            "<think>weighing",
            " it</think>The answer.",
        ]);
        expect(reasoningParts(parts)).toBe("weighing it");
        expect(textParts(parts)).toBe("The answer.");
        expect(parts.some((part) => part.type === "reasoning-end")).toBe(true);
    });

    it("recovers a tool call from prose and hides the markup", async () => {
        const { parts } = await runStream([
            "Calling tool.\n<tool_call>",
            `{"name":"${TOOL}","arguments":{"query":"MIKE"}}`,
            "</tool_call>",
        ]);
        expect(textParts(parts)).toBe("Calling tool.\n");
        expect(
            parts.filter((part) => part.type === "tool-call"),
        ).toEqual([
            {
                type: "tool-call",
                toolCallId: "call_text_0_0_0",
                toolName: TOOL,
                input: JSON.stringify({ query: "MIKE" }),
            },
        ]);
        expect(parts.at(-1)).toMatchObject({
            finishReason: { unified: "tool-calls", raw: "stop" },
        });
    });

    it("leaves a provider's own structured tool call alone", async () => {
        const middleware = localModelToleranceMiddleware();
        const doStream = vi.fn().mockResolvedValue({
            stream: streamOf([
                { type: "stream-start", warnings: [] },
                {
                    type: "tool-call",
                    toolCallId: "real-1",
                    toolName: TOOL,
                    input: "{}",
                },
                {
                    type: "finish",
                    usage: USAGE,
                    finishReason: { unified: "tool-calls", raw: "tool_calls" },
                },
            ]),
        });
        const result = await middleware.wrapStream!({
            doStream,
            doGenerate: vi.fn(),
            params: {},
            model: {} as AnyPart,
        } as AnyPart);
        const parts = await collect(result.stream);
        expect(parts.filter((part) => part.type === "tool-call")).toHaveLength(
            1,
        );
        expect(parts.at(-1)).toMatchObject({
            finishReason: { unified: "tool-calls" },
        });
    });

    it("surfaces an unrecoverable tool call as a stream error", async () => {
        const { parts } = await runStream([
            "<tool_call>{not a tool at all}</tool_call>",
        ]);
        const error = parts.find((part) => part.type === "error");
        expect(error).toBeDefined();
        expect(String(error.error)).toMatch(
            /did not identify an executable tool|could not recover/,
        );
    });

    it("answers a tool-declaring turn through the non-streaming endpoint", async () => {
        const middleware = localModelToleranceMiddleware();
        const doStream = vi.fn();
        const doGenerate = vi.fn().mockResolvedValue({
            content: [
                {
                    type: "text",
                    text: `<tool_call>{"name":"${TOOL}","arguments":{"query":"MIKE"}}</tool_call>`,
                },
            ],
            finishReason: STOP,
            usage: USAGE,
            warnings: [],
        });
        const result = await middleware.wrapStream!({
            doStream,
            doGenerate,
            params: { tools: [{ type: "function", name: TOOL }] },
            model: {} as AnyPart,
        } as AnyPart);
        const parts = await collect(result.stream);

        expect(doGenerate).toHaveBeenCalledTimes(1);
        expect(doStream).not.toHaveBeenCalled();
        expect(parts.filter((part) => part.type === "tool-call")).toEqual([
            {
                type: "tool-call",
                toolCallId: "call_text_0_0_0",
                toolName: TOOL,
                input: JSON.stringify({ query: "MIKE" }),
            },
        ]);
    });

    it("does not run a tool call the output limit cut off, in a tool-declaring turn", async () => {
        const middleware = localModelToleranceMiddleware();
        const doGenerate = vi.fn().mockResolvedValue({
            content: [{ type: "text", text: CUT_OFF_CALL }],
            finishReason: LENGTH,
            usage: USAGE,
            warnings: [],
        });
        const result = await middleware.wrapStream!({
            doStream: vi.fn(),
            doGenerate,
            params: { tools: [{ type: "function", name: "generate_docx" }] },
            model: {} as AnyPart,
        } as AnyPart);
        const parts = await collect(result.stream);

        expect(parts.filter((part) => part.type === "tool-call")).toEqual([]);
        expect(parts.some((part) => part.type === "error")).toBe(false);
        // The markup stays hidden, and the step still ends as cut off.
        expect(textParts(parts)).toBe("Drafting it now.\n");
        expect(parts.at(-1)).toMatchObject({
            type: "finish",
            finishReason: LENGTH,
        });
    });

    it("does not run a tool call the output limit cut off, in a streamed turn", async () => {
        const { parts } = await runStream(
            [CUT_OFF_CALL.slice(0, 40), CUT_OFF_CALL.slice(40)],
            {},
            LENGTH,
        );

        expect(parts.filter((part) => part.type === "tool-call")).toEqual([]);
        expect(parts.some((part) => part.type === "error")).toBe(false);
        expect(textParts(parts)).toBe("Drafting it now.\n");
        expect(parts.at(-1)).toMatchObject({
            type: "finish",
            finishReason: LENGTH,
        });
    });

    it("still recovers an unclosed tool call from a reply that ended on its own", async () => {
        const { parts } = await runStream([
            `<tool_call>{"name":"${TOOL}","arguments":{"query":"MIKE"}`,
        ]);
        expect(parts.filter((part) => part.type === "tool-call")).toEqual([
            {
                type: "tool-call",
                toolCallId: "call_text_0_0_0",
                toolName: TOOL,
                input: JSON.stringify({ query: "MIKE" }),
            },
        ]);
        expect(parts.at(-1)).toMatchObject({
            finishReason: { unified: "tool-calls", raw: "stop" },
        });
    });
});

describe("localModelToleranceMiddleware — generate", () => {
    it("recovers a tool call and strips the markup from the text", async () => {
        const middleware = localModelToleranceMiddleware();
        const doGenerate = vi.fn().mockResolvedValue({
            content: [
                {
                    type: "text",
                    text: `Calling tool.\n<tool_call>{"name":"${TOOL}","arguments":{"query":"MIKE"}}</tool_call>`,
                },
            ],
            finishReason: STOP,
            usage: USAGE,
            warnings: [],
        });
        const result = await middleware.wrapGenerate!({
            doGenerate,
            doStream: vi.fn(),
            params: {},
            model: {} as AnyPart,
        } as AnyPart);

        expect(result.content).toEqual([
            { type: "text", text: "Calling tool.\n" },
            {
                type: "tool-call",
                toolCallId: "call_text_0_0_0",
                toolName: TOOL,
                input: JSON.stringify({ query: "MIKE" }),
            },
        ]);
        expect(result.finishReason).toEqual({
            unified: "tool-calls",
            raw: "stop",
        });
    });

    it("moves think prose into a reasoning part", async () => {
        const middleware = localModelToleranceMiddleware();
        const doGenerate = vi.fn().mockResolvedValue({
            content: [
                { type: "text", text: "<think>hmm</think>Done." },
            ],
            finishReason: STOP,
            usage: USAGE,
            warnings: [],
        });
        const result = await middleware.wrapGenerate!({
            doGenerate,
            doStream: vi.fn(),
            params: {},
            model: {} as AnyPart,
        } as AnyPart);

        expect(result.content).toEqual([
            { type: "reasoning", text: "hmm" },
            { type: "text", text: "Done." },
        ]);
        expect(result.finishReason).toEqual(STOP);
    });

    it("does not run a tool call the output limit cut off", async () => {
        const middleware = localModelToleranceMiddleware();
        const doGenerate = vi.fn().mockResolvedValue({
            content: [{ type: "text", text: CUT_OFF_CALL }],
            finishReason: LENGTH,
            usage: USAGE,
            warnings: [],
        });
        const result = await middleware.wrapGenerate!({
            doGenerate,
            doStream: vi.fn(),
            params: {},
            model: {} as AnyPart,
        } as AnyPart);

        expect(result.content).toEqual([
            { type: "text", text: "Drafting it now.\n" },
        ]);
        expect(result.finishReason).toEqual(LENGTH);
    });
});

describe("localModelToleranceMiddleware — in a model turn", () => {
    it("ends a turn whose tool call the output limit cut off with the output-limit notice", async () => {
        const [{ MockLanguageModelV3 }, { wrapLanguageModel }] =
            await Promise.all([import("ai/test"), import("ai")]);
        const model = new MockLanguageModelV3({
            doGenerate: async () => ({
                content: [{ type: "text", text: CUT_OFF_CALL }],
                finishReason: LENGTH,
                usage: {
                    inputTokens: {
                        total: 10,
                        noCache: 10,
                        cacheRead: undefined,
                        cacheWrite: undefined,
                    },
                    outputTokens: { total: 5, text: 5, reasoning: 0 },
                },
                warnings: [],
            }),
        });
        const runTools = vi.fn(async () => []);

        const result = await streamAiSdk(
            {
                model: "m",
                systemPrompt: "S",
                messages: [{ role: "user", content: "Draft the letter" }],
                tools: [
                    {
                        type: "function",
                        function: {
                            name: "generate_docx",
                            description: "Create a document.",
                            parameters: {
                                type: "object",
                                properties: {
                                    title: { type: "string" },
                                    sections: { type: "array" },
                                },
                            },
                        },
                    },
                ],
                maxIterations: 5,
                runTools,
            },
            config(
                wrapLanguageModel({
                    model,
                    middleware: localModelToleranceMiddleware(),
                }) as never,
            ),
        );

        expect(runTools).not.toHaveBeenCalled();
        expect(model.doGenerateCalls).toHaveLength(1);
        expect(result.fullText).toBe(
            `Drafting it now.
${stopNotice(1, 5, "length")}`,
        );
    });
});
