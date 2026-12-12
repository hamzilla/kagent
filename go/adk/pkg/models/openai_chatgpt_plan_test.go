package models

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3/option"
	"github.com/stretchr/testify/require"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"

	"github.com/kagent-dev/kagent/go/core/pkg/env"
)

func TestChatGPTPlanToolRoundTrip(t *testing.T) {
	t.Run("Given a signed-in user's tool, when ADK requests a tool and sends its result, assert that both provider requests stream and replay the tool context", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
		t.Setenv("OPENAI_BASE_URL", "https://configured-elsewhere.invalid/v1")
		m, err := NewOpenAIModel(context.Background(), &OpenAIConfig{
			Model: "account-model", APIFormat: OpenAIAPIFormatResponses, APIKey: env.EgressCredentialPlaceholder,
		})
		require.NoError(t, err)

		requests := 0
		setChatGPTPlanTestTransport(m, func(req *http.Request) (*http.Response, error) {
			requests++
			require.Equal(t, "https://api.openai.com/v1/responses", req.URL.String())
			require.Equal(t, "Bearer "+env.EgressCredentialPlaceholder, req.Header.Get("Authorization"))
			var body struct {
				Stream       bool                         `json:"stream"`
				Store        *bool                        `json:"store"`
				Model        string                       `json:"model"`
				Instructions string                       `json:"instructions"`
				Input        []map[string]json.RawMessage `json:"input"`
				Tools        json.RawMessage              `json:"tools"`
			}
			require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
			require.True(t, body.Stream)
			require.Equal(t, new(false), body.Store)
			require.Equal(t, "account-model", body.Model)
			require.Equal(t, "Use the calculator", body.Instructions)
			require.Empty(t, body.Tools)
			require.JSONEq(t, `"additional_tools"`, string(body.Input[0]["type"]))
			require.JSONEq(t, `[{"type":"function","name":"calculator","description":"","parameters":{"type":"object","properties":{}},"strict":false}]`, string(body.Input[0]["tools"]))

			if requests == 1 {
				require.Len(t, body.Input, 2)
				return chatGPTPlanStream(
					`{"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"}}`,
					`{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_1","namespace":"calculator","name":"calculator","arguments":"{}"}}`,
					chatGPTPlanCompleted,
				), nil
			}

			require.Len(t, body.Input, 5)
			require.JSONEq(t, `"opaque"`, string(body.Input[2]["encrypted_content"]))
			require.JSONEq(t, `"calculator"`, string(body.Input[3]["namespace"]))
			require.JSONEq(t, `"call_1"`, string(body.Input[3]["call_id"]))
			require.JSONEq(t, `"call_1"`, string(body.Input[4]["call_id"]))
			require.JSONEq(t, `"42"`, string(body.Input[4]["output"]))
			return chatGPTPlanStream(
				`{"type":"response.output_text.delta","delta":"42"}`,
				chatGPTPlanCompleted,
			), nil
		})

		req := &model.LLMRequest{
			Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Calculate.")}}},
			Config: &genai.GenerateContentConfig{
				SystemInstruction: &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("Use the calculator")}},
				Tools:             []*genai.Tool{{FunctionDeclarations: []*genai.FunctionDeclaration{{Name: "calculator"}}}},
			},
		}
		var toolCall *genai.Content
		for resp, err := range m.GenerateContent(context.Background(), req, false) {
			require.NoError(t, err)
			require.True(t, resp.TurnComplete)
			toolCall = resp.Content
		}
		require.NotNil(t, toolCall)
		require.Len(t, toolCall.Parts, 1)
		require.Equal(t, "calculator", toolCall.Parts[0].FunctionCall.Name)

		result := genai.NewPartFromFunctionResponse("calculator", map[string]any{"result": "42"})
		result.FunctionResponse.ID = toolCall.Parts[0].FunctionCall.ID
		req.Contents = append(req.Contents, toolCall, &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{result}})
		var replies []string
		for resp, err := range m.GenerateContent(context.Background(), req, false) {
			require.NoError(t, err)
			require.True(t, resp.TurnComplete)
			replies = append(replies, resp.Content.Parts[0].Text)
		}
		require.Equal(t, []string{"42"}, replies)
		require.Equal(t, 2, requests)
	})
}

func TestChatGPTPlanReplaysToolBatches(t *testing.T) {
	t.Run("Given parallel calls followed by a dependent tool call, when ADK replays their results, assert that the provider receives complete ordered batches", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
		m, err := NewOpenAIModel(t.Context(), &OpenAIConfig{
			Model: "account-model", APIFormat: OpenAIAPIFormatResponses, APIKey: env.EgressCredentialPlaceholder,
		})
		require.NoError(t, err)

		firstReasoning := `{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque-1","status":"completed"}`
		secondReasoning := `{"type":"reasoning","id":"rs_2","summary":[],"encrypted_content":"opaque-2"}`
		lastReasoning := `{"type":"reasoning","id":"rs_3","summary":[],"encrypted_content":"opaque-3"}`
		first := `{"type":"function_call","id":"fc_1","call_id":"call_1","namespace":"first","name":"first","arguments":"{}"}`
		second := `{"type":"function_call","id":"fc_2","call_id":"call_2","namespace":"second","name":"second","arguments":"{}"}`
		followup := `{"type":"function_call","id":"fc_3","call_id":"call_3","namespace":"followup","name":"followup","arguments":"{}"}`

		type wireItem struct {
			Type      string `json:"type"`
			CallID    string `json:"call_id"`
			ID        string `json:"id"`
			Namespace string `json:"namespace"`
			Encrypted string `json:"encrypted_content"`
			Output    string `json:"output"`
			Status    string `json:"status"`
		}
		expected := []wireItem{
			{Type: "reasoning", ID: "rs_1", Encrypted: "opaque-1"},
			{Type: "function_call", CallID: "call_1", ID: "fc_1", Namespace: "first"},
			{Type: "reasoning", ID: "rs_2", Encrypted: "opaque-2"},
			{Type: "function_call", CallID: "call_2", ID: "fc_2", Namespace: "second"},
			{Type: "reasoning", ID: "rs_3", Encrypted: "opaque-3"},
			{Type: "function_call_output", CallID: "call_1", Output: "result first"},
			{Type: "function_call_output", CallID: "call_2", Output: "result second"},
		}

		requests := 0
		setChatGPTPlanTestTransport(m, func(req *http.Request) (*http.Response, error) {
			requests++
			var body struct {
				Input []wireItem `json:"input"`
			}
			require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
			switch requests {
			case 1:
				return chatGPTPlanStream(
					`{"type":"response.output_item.done","output_index":3,"item":`+second+`}`,
					`{"type":"response.output_item.done","output_index":0,"item":`+firstReasoning+`}`,
					`{"type":"response.output_item.done","output_index":1,"item":`+first+`}`,
					`{"type":"response.output_item.done","output_index":2,"item":`+secondReasoning+`}`,
					`{"type":"response.output_item.done","output_index":4,"item":`+lastReasoning+`}`,
					chatGPTPlanCompletedWithOutput(firstReasoning, first, secondReasoning, second, lastReasoning),
				), nil
			case 2:
				require.Equal(t, expected, body.Input[1:])
				return chatGPTPlanStream(
					`{"type":"response.output_item.done","output_index":0,"item":`+followup+`}`,
					chatGPTPlanCompletedWithOutput(followup),
				), nil
			default:
				require.Equal(t, append(expected,
					wireItem{Type: "function_call", CallID: "call_3", ID: "fc_3", Namespace: "followup"},
					wireItem{Type: "function_call_output", CallID: "call_3", Output: "result followup"},
				), body.Input[1:])
				return chatGPTPlanStream(`{"type":"response.output_text.delta","delta":"done"}`, chatGPTPlanCompleted), nil
			}
		})

		req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Run tools.")}}}}
		for _, expectedCalls := range [][]string{{"first", "second"}, {"followup"}} {
			var calls *genai.Content
			for resp, err := range m.GenerateContent(t.Context(), req, false) {
				require.NoError(t, err)
				calls = resp.Content
			}
			require.NotNil(t, calls)
			require.Len(t, calls.Parts, len(expectedCalls))
			results := &genai.Content{Role: genai.RoleUser}
			for i, part := range calls.Parts {
				call := part.FunctionCall
				require.Equal(t, expectedCalls[i], call.Name)
				result := genai.NewPartFromFunctionResponse(call.Name, map[string]any{"result": "result " + call.Name})
				result.FunctionResponse.ID = call.ID
				results.Parts = append(results.Parts, result)
			}
			slices.Reverse(results.Parts)
			req.Contents = append(req.Contents, calls, results)
		}
		var text string
		for resp, err := range m.GenerateContent(t.Context(), req, false) {
			require.NoError(t, err)
			text = resp.Content.Parts[0].Text
		}
		require.Equal(t, "done", text)
		require.Equal(t, 3, requests)
	})
}

func chatGPTPlanCompletedWithOutput(items ...string) string {
	return `{"type":"response.completed","response":{"status":"completed","output":[` + strings.Join(items, ",") + `]}}`
}

func TestChatGPTPlanTruncatedStream(t *testing.T) {
	t.Run("Given a signed-in caller, when the provider disconnects before completing, assert that ADK receives an error", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
		m, err := NewOpenAIModel(context.Background(), &OpenAIConfig{APIFormat: OpenAIAPIFormatResponses, APIKey: env.EgressCredentialPlaceholder})
		require.NoError(t, err)
		setChatGPTPlanTestTransport(m, func(*http.Request) (*http.Response, error) {
			return chatGPTPlanStream(`{"type":"response.output_text.delta","delta":"partial"}`), nil
		})

		req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Hello")}}}}
		var calls int
		for resp, err := range m.GenerateContent(context.Background(), req, false) {
			calls++
			require.Nil(t, resp)
			require.ErrorContains(t, err, "without response.completed")
		}
		require.Equal(t, 1, calls)
	})
}

func TestChatGPTPlanSanitizesHTTPFailures(t *testing.T) {
	scenarios := []struct {
		name     string
		status   int
		body     string
		recovery string
		code     string
	}{
		{"a direct admission rejection", http.StatusUnauthorized, `{"detail":"raw-secret-detail"}`, "verify the selected ChatGPT account", ""},
		{"a scope rejection", http.StatusForbidden, `{"error":{"code":"chatpass_v2_scope_not_authorized","message":"raw-secret-detail"}}`, "verify the OAuth client", "chatpass_v2_scope_not_authorized"},
		{"an exhausted allowance", http.StatusTooManyRequests, `{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"raw-secret-detail"}}`, "Review Usage in ChatGPT settings", "subscription_sharing_usage_limit_exceeded"},
		{"an unrecognized code", http.StatusTooManyRequests, `{"error":{"code":"raw-secret-code","param":"raw-secret-param","message":"raw-secret-detail"}}`, "rate limited", ""},
	}

	for _, scenario := range scenarios {
		t.Run("Given an egress-bound ChatGPT credential, when the provider returns "+scenario.name+", assert that the request stops and returns safe recovery text", func(t *testing.T) {
			t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
			t.Setenv("OPENAI_API_KEY", "sk-paid-fallback")
			m, err := NewOpenAIModel(t.Context(), &OpenAIConfig{
				Model: "account-model", APIFormat: OpenAIAPIFormatResponses, APIKey: env.EgressCredentialPlaceholder,
			})
			require.NoError(t, err)
			var requests int
			setChatGPTPlanTestTransport(m, func(req *http.Request) (*http.Response, error) {
				requests++
				require.Equal(t, "https://api.openai.com/v1/responses", req.URL.String())
				require.Equal(t, "Bearer "+env.EgressCredentialPlaceholder, req.Header.Get("Authorization"))
				return &http.Response{
					StatusCode: scenario.status,
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body:       io.NopCloser(strings.NewReader(scenario.body)),
				}, nil
			})

			req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Hello")}}}}
			var calls int
			for resp, err := range m.GenerateContent(t.Context(), req, false) {
				calls++
				require.Nil(t, resp)
				require.ErrorContains(t, err, "HTTP "+strconv.Itoa(scenario.status))
				require.ErrorContains(t, err, scenario.recovery)
				if scenario.code != "" {
					require.ErrorContains(t, err, scenario.code)
				}
				require.NotContains(t, err.Error(), "raw-secret")
				require.NotContains(t, err.Error(), "sk-paid-fallback")
			}
			require.Equal(t, 1, calls)
			require.Equal(t, 1, requests)
		})
	}
}

func TestChatGPTPlanSanitizesFailedStream(t *testing.T) {
	t.Run("Given an egress-bound ChatGPT credential, when the stream fails with a documented code, assert that only its code and safe recovery are returned", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
		m, err := NewOpenAIModel(t.Context(), &OpenAIConfig{
			Model: "account-model", APIFormat: OpenAIAPIFormatResponses, APIKey: env.EgressCredentialPlaceholder,
		})
		require.NoError(t, err)
		setChatGPTPlanTestTransport(m, func(*http.Request) (*http.Response, error) {
			return chatGPTPlanStream(`{"type":"error","code":"subscription_sharing_usage_limit_exceeded","message":"raw-secret-detail"}`), nil
		})
		req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Hello")}}}}
		var calls int
		for resp, err := range m.GenerateContent(t.Context(), req, false) {
			calls++
			require.Nil(t, resp)
			require.ErrorContains(t, err, "subscription_sharing_usage_limit_exceeded")
			require.NotContains(t, err.Error(), "raw-secret-detail")
		}
		require.Equal(t, 1, calls)
	})
}

func TestChatGPTPlanConfigGuard(t *testing.T) {
	scenarios := []struct {
		name   string
		config OpenAIConfig
		error  string
	}{
		{"a Chat Completions format", OpenAIConfig{}, "apiFormat responses"},
		{"a different base URL", OpenAIConfig{APIFormat: OpenAIAPIFormatResponses, BaseUrl: "https://example.invalid/v1"}, "public OpenAI API base URL"},
		{"a sampling option", OpenAIConfig{APIFormat: OpenAIAPIFormatResponses, TopP: new(0.5)}, "does not support"},
		{"a direct API key", OpenAIConfig{APIFormat: OpenAIAPIFormatResponses, APIKey: "sk-paid-key"}, "egress-bound Sign in with ChatGPT credential"},
		{"an environment API key", OpenAIConfig{APIFormat: OpenAIAPIFormatResponses}, "egress-bound Sign in with ChatGPT credential"},
	}
	for _, scenario := range scenarios {
		t.Run("Given SIWC is enabled, when creating a model with "+scenario.name+", assert that startup rejects the model", func(t *testing.T) {
			t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
			t.Setenv("OPENAI_API_KEY", "sk-environment-key")
			_, err := NewOpenAIModel(context.Background(), &scenario.config)
			require.ErrorContains(t, err, scenario.error)
		})
	}
}

func TestChatGPTPlanOptOut(t *testing.T) {
	t.Run("Given SIWC is disabled, when using an API key with Responses, assert that the custom URL and non-streaming request are retained", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "false")
		m, err := NewOpenAIModel(context.Background(), &OpenAIConfig{
			Model: "api-model", APIFormat: OpenAIAPIFormatResponses, APIKey: "mock-api-key",
			BaseUrl: "https://example.invalid/v1", TopP: new(0.5),
		})
		require.NoError(t, err)
		setChatGPTPlanTestTransport(m, func(req *http.Request) (*http.Response, error) {
			require.Equal(t, "https://example.invalid/v1/responses", req.URL.String())
			require.Equal(t, "Bearer mock-api-key", req.Header.Get("Authorization"))
			var body map[string]any
			require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
			require.NotContains(t, body, "store")
			require.NotEqual(t, true, body["stream"])
			require.Equal(t, 0.5, body["top_p"])
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"status":"completed","output":[]}`)),
			}, nil
		})
		req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Hello")}}}}
		var calls int
		for resp, err := range m.GenerateContent(context.Background(), req, false) {
			calls++
			require.NoError(t, err)
			require.True(t, resp.TurnComplete)
		}
		require.Equal(t, 1, calls)
	})
}

const chatGPTPlanCompleted = `{"type":"response.completed","response":{"status":"completed"}}`

func chatGPTPlanStream(events ...string) *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader("data: " + strings.Join(events, "\n\ndata: ") + "\n\n")),
	}
}

type chatGPTPlanRoundTripper func(*http.Request) (*http.Response, error)

func (f chatGPTPlanRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func setChatGPTPlanTestTransport(m *OpenAIModel, transport chatGPTPlanRoundTripper) {
	m.Client.Responses.Options = append(m.Client.Responses.Options, option.WithHTTPClient(&http.Client{Transport: transport}))
}

func TestChatGPTPlanReportsNestedStreamErrorCode(t *testing.T) {
	t.Run("Given an egress-bound ChatGPT credential, when the stream sends a nested error object, assert that only its enum code is returned", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
		m, err := NewOpenAIModel(t.Context(), &OpenAIConfig{
			Model: "account-model", APIFormat: OpenAIAPIFormatResponses, APIKey: env.EgressCredentialPlaceholder,
		})
		require.NoError(t, err)
		setChatGPTPlanTestTransport(m, func(*http.Request) (*http.Response, error) {
			return chatGPTPlanStream(`{"type":"error","error":{"type":"invalid_request_error","code":"unsupported_parameter","param":"input[2].id","message":"raw-secret-detail"}}`), nil
		})
		req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Hello")}}}}
		var calls int
		for resp, err := range m.GenerateContent(t.Context(), req, false) {
			calls++
			require.Nil(t, resp)
			require.ErrorContains(t, err, "[unsupported_parameter] at input[2].id")
			require.NotContains(t, err.Error(), "raw-secret-detail")
		}
		require.Equal(t, 1, calls)
	})
}

func TestChatGPTPlanBehindAIGateway(t *testing.T) {
	t.Run("Given plan mode with tokenPassthrough and a gateway base URL, when ADK calls the model, assert the request goes to the gateway with the caller's bearer and plan request shaping", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
		m, err := NewOpenAIModel(t.Context(), &OpenAIConfig{
			Model: "gpt-plan", APIFormat: OpenAIAPIFormatResponses, APIKeyPassthrough: true,
			BaseUrl: "http://ai-gateway.example.svc:8080/llm/chatgpt/personal-x-agent/v1",
		})
		require.NoError(t, err)
		var requests int
		setChatGPTPlanTestTransport(m, func(req *http.Request) (*http.Response, error) {
			requests++
			require.Equal(t, "http://ai-gateway.example.svc:8080/llm/chatgpt/personal-x-agent/v1/responses", req.URL.String())
			require.Equal(t, "Bearer caller-jwt", req.Header.Get("Authorization"))
			var body map[string]any
			require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
			require.Equal(t, true, body["stream"])
			require.Equal(t, false, body["store"])
			return chatGPTPlanStream(`{"type":"response.output_text.delta","delta":"ok"}`, chatGPTPlanCompleted), nil
		})
		ctx := context.WithValue(t.Context(), BearerTokenKey, "caller-jwt")
		req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("Hello")}}}}
		for resp, err := range m.GenerateContent(ctx, req, false) {
			require.NoError(t, err)
			require.Equal(t, "ok", resp.Content.Parts[0].Text)
		}
		require.Equal(t, 1, requests)
	})

	t.Run("Given plan mode with tokenPassthrough, when no base URL is set, assert startup rejects the model", func(t *testing.T) {
		t.Setenv("KAGENT_OPENAI_CHATGPT_PLAN", "true")
		_, err := NewOpenAIModel(t.Context(), &OpenAIConfig{APIFormat: OpenAIAPIFormatResponses, APIKeyPassthrough: true})
		require.ErrorContains(t, err, "requires the AI gateway base URL")
	})
}
