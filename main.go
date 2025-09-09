package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/joho/godotenv"
	openai "github.com/openai/openai-go/v2"
	"github.com/openai/openai-go/v2/option"
)

type tavilyArgs struct {
	Query      string `json:"query"`
	MaxResults int    `json:"max_results,omitempty"`
}

type tavilyResult struct {
	// Minimal fields we’ll use; Tavily returns more.
	Results []struct {
		Title   string `json:"title"`
		URL     string `json:"url"`
		Snippet string `json:"content"`
	} `json:"results"`
	Answer string `json:"answer"`
}

func callTavily(ctx context.Context, apiKey, query string, max int) (string, error) {
	if max <= 0 {
		max = 5
	}
	body := map[string]any{
		"query":        query,
		"max_results":  max,
		"search_depth": "basic",
	}
	j, _ := json.Marshal(body)

	req, err := http.NewRequestWithContext(ctx, "POST", "https://api.tavily.com/search", strings.NewReader(string(j)))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)

	httpClient := &http.Client{Timeout: 20 * time.Second}
	resp, err := httpClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	var tr tavilyResult
	if err := json.NewDecoder(resp.Body).Decode(&tr); err != nil {
		return "", err
	}

	// Build a concise string for the model
	var b strings.Builder
	if tr.Answer != "" {
		b.WriteString("Answer: " + tr.Answer + "\n")
	}
	for i, r := range tr.Results {
		if i >= 3 {
			break
		}
		fmt.Fprintf(&b, "- %s — %s\n  %s\n", r.Title, r.URL, r.Snippet)
	}
	if b.Len() == 0 {
		return "No results.", nil
	}
	return b.String(), nil
}

func main() {
	err := godotenv.Load()
	if err != nil {
		log.Fatal("Error loading .env file")
	}

	openAIKey := os.Getenv("OPENAI_API_KEY")
	tavilyKey := os.Getenv("TAVILY_API_KEY")
	if openAIKey == "" || tavilyKey == "" {
		fmt.Println("Please set OPENAI_API_KEY and TAVILY_API_KEY")
		os.Exit(1)
	}

	ctx := context.Background()
	client := openai.NewClient(option.WithAPIKey(openAIKey))

	// Define the Tavily tool (function) for tool-calling
	tools := []openai.ChatCompletionToolUnionParam{
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Function: openai.FunctionDefinitionParam{
					Name:        "tavily_search",
					Description: openai.String("Web search via Tavily to get fresh info. Use for questions needing current web results."),
					Parameters: openai.FunctionParameters{
						"type": "object",
						"properties": map[string]any{
							"query": map[string]any{
								"type":        "string",
								"description": "Search query",
							},
							"max_results": map[string]any{
								"type":        "integer",
								"description": "Max number of results (default 5)",
							},
						},
						"required": []string{"query"},
					},
				},
			},
		},
	}

	// Conversation state
	messages := []openai.ChatCompletionMessageParamUnion{
		openai.SystemMessage("You are a helpful terminal chatbot. Use tavily_search when you need live web info."),
	}

	reader := bufio.NewReader(os.Stdin)
	fmt.Println("Terminal Chatbot (type 'exit' to quit)")
	for {
		fmt.Print("\nYou: ")
		line, _ := reader.ReadString('\n')
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if line == "exit" {
			break
		}
		messages = append(messages, openai.UserMessage(line))

		for {
			// Ask the model (allowing tool calls)
			resp, err := client.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
				Messages: messages,
				Tools:    tools,
				// Pick any tool-call-capable model you have access to:
				Model: openai.ChatModelGPT4o, // or openai.ChatModelGPT4oMini, etc.
			})
			if err != nil {
				fmt.Println("Error:", err)
				break
			}

			choice := resp.Choices[0]
			assistantMsg := choice.Message

			// If model called a tool, fulfill it and loop once more
			if len(assistantMsg.ToolCalls) > 0 {
				messages = append(messages, assistantMsg.ToParam()) // add the assistant message that requested the tool(s)

				for _, tc := range assistantMsg.ToolCalls {
					if tc.Function.Name == "tavily_search" {
						var args tavilyArgs
						_ = json.Unmarshal([]byte(tc.Function.Arguments), &args)
						out, err := callTavily(ctx, tavilyKey, args.Query, args.MaxResults)
						if err != nil {
							out = "Tavily error: " + err.Error()
						}
						// Add a tool result message back to the conversation
						messages = append(messages, openai.ToolMessage(out, tc.ID))
					}
				}
				// Continue the inner loop to let the model use tool results
				continue
			}

			// No tool call: print final answer and store it
			fmt.Println("Bot:", assistantMsg.Content)
			messages = append(messages, assistantMsg.ToParam())
			break
		}
	}
}
