use super::*;
use futures_util::StreamExt;
use serde_json::json;
use std::time::Duration;

/// Uses the installed SDK's test-only endpoint builder without changing production URL policy.
fn client(base: String, options: LlmOptions) -> GeminiClient {
    let mut url = crate::catalog::fixture_url("gemini:///gemini-3.8-flash").unwrap();
    url.api_key = Some("STREAM-SECRET".into());
    let client = gemini_rust::client::GeminiBuilder::new("STREAM-SECRET")
        .with_model(GeminiModel::Custom("models/gemini-3.8-flash".into()))
        .with_base_url(base.parse().unwrap())
        .build()
        .unwrap();
    GeminiClient {
        client,
        options,
        url,
    }
}

/// Encodes one generateContent response as an SDK-readable SSE data event.
fn frame(value: Value) -> String {
    format!("data: {value}\n\n")
}

/// Creates one selected candidate chunk, with native termination only when requested.
fn chunk(parts: Value, reason: Value) -> Value {
    let mut value = json!({"responseId":"r", "modelVersion":"echo", "candidates":[{"index":0,"content":{"role":"model","parts":parts}}]});
    if !reason.is_null() {
        value["candidates"][0]["finishReason"] = reason;
    }
    value
}

/// Builds the paired complete-response fixture with identical native parts and metadata.
fn visible_response() -> LlmResponse {
    let mut final_value = chunk(
        json!([{"text":"private","thought":true},{"text":"Hello"},{"text":"🙂"}]),
        json!("STOP"),
    );
    final_value["usageMetadata"] =
        json!({"promptTokenCount":8,"candidatesTokenCount":3,"totalTokenCount":11});
    map_response(serde_json::from_value(final_value).unwrap(), false).unwrap()
}

/// Real SDK transport yields multipart visible text early and waits for trailing reported usage.
#[tokio::test]
async fn sdk_stream_preserves_visible_parts_and_final_usage() {
    let early = frame(chunk(
        json!([{"text":"private", "thought":true},{"text":"Hello"}]),
        Value::Null,
    ));
    let late = format!(
        "{}{}",
        frame(chunk(json!([{"text":"🙂"}]), json!("STOP"))),
        frame(
            json!({"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":3,"totalTokenCount":11}})
        )
    );
    let (base, requests) = crate::providers::tests::http::serve_stream(
        vec![(early, Duration::ZERO), (late, Duration::from_millis(600))],
        0,
    );
    let client = client(base, LlmOptions::default().with_max_output_tokens(20));
    let mut stream = client
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    let early = tokio::time::timeout(Duration::from_millis(300), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(early, LlmEvent::TextDelta { text } if text == "Hello"));
    assert!(
        matches!(stream.next().await.unwrap().unwrap(), LlmEvent::TextDelta { text } if text == "🙂")
    );
    let LlmEvent::Completed { response } = stream.next().await.unwrap().unwrap() else {
        panic!("expected completed")
    };
    let expected = visible_response();
    crate::providers::tests::http::assert_response_eq(&response, &expected);
    assert!(matches!(response.output, LlmOutput::Output(value) if value == "Hello🙂"));
    let usage = response.usage.unwrap();
    assert_eq!(usage.input, Some(8));
    assert_eq!(usage.output, Some(3));
    assert_eq!(response.provider_model.as_deref(), Some("echo"));
    assert!(stream.next().await.is_none());
    assert!(stream.next().await.is_none());
    let request = requests.recv().unwrap();
    assert!(request.starts_with("POST /models/gemini-3.8-flash:streamGenerateContent?alt=sse "));
    assert!(request.contains("\"maxOutputTokens\":20"));
}

/// Complete native function parts surface as tool progress and retain continuation signatures.
#[tokio::test]
async fn sdk_stream_preserves_tool_calls_and_signatures() {
    let body = frame(chunk(
        json!([
            {"functionCall":{"name":"lookup","args":{"city":"Delhi"}},"thoughtSignature":"sig1"},
            {"functionCall":{"name":"lookup","args":{"city":"Mumbai"}},"thoughtSignature":"sig2"}
        ]),
        json!("STOP"),
    ));
    let (base, _requests) =
        crate::providers::tests::http::serve_content(200, "text/event-stream", body);
    let client = client(base, LlmOptions::default());
    let mut stream = client
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    for index in 0..2 {
        let LlmEvent::ToolCallDelta {
            index: got,
            id,
            name_delta,
            arguments_delta,
        } = stream.next().await.unwrap().unwrap()
        else {
            panic!("expected tool progress")
        };
        assert_eq!(got, index);
        assert_eq!(id.as_deref(), Some(format!("lookup_{index}").as_str()));
        assert_eq!(name_delta.as_deref(), Some("lookup"));
        assert!(
            serde_json::from_str::<Value>(&arguments_delta)
                .unwrap()
                .is_object()
        );
    }
    let LlmEvent::Completed { response } = stream.next().await.unwrap().unwrap() else {
        panic!("expected completed")
    };
    let LlmOutput::ToolCalls { calls, .. } = response.output else {
        panic!("expected calls")
    };
    for (index, call) in calls.iter().enumerate() {
        assert_eq!(
            call.thought_signatures,
            Some(vec![format!("sig{}", index + 1)])
        );
    }
    assert_eq!(calls[1].args["city"], "Mumbai");
    assert!(stream.next().await.is_none());
}

/// SDK EOF without stop evidence and token-limited JSON are failures, never final output.
#[tokio::test]
async fn sdk_stream_rejects_missing_stop_and_output_limit() {
    for reason in [Value::Null, json!("MAX_TOKENS")] {
        let body = frame(chunk(json!([{"text":"{"}]), reason.clone()));
        let (base, _requests) =
            crate::providers::tests::http::serve_content(200, "text/event-stream", body);
        let client = client(
            base,
            LlmOptions::default().with_output_schema(json!({"type":"object"})),
        );
        let mut stream = client
            .execute_stream(&[Message::user("hello")])
            .await
            .unwrap();
        let error = if reason.is_null() {
            stream.next().await.unwrap().unwrap();
            stream.next().await.unwrap().err().unwrap()
        } else {
            stream.next().await.unwrap().err().unwrap()
        };
        assert_eq!(
            error.kind(),
            if reason.is_null() {
                crate::ErrorKind::InvalidResponse
            } else {
                crate::ErrorKind::OutputLimitReached
            }
        );
        assert!(stream.next().await.is_none());
    }
}

/// SDK transfer errors remain transport failures even after native stop evidence arrived.
#[tokio::test]
async fn sdk_stream_classifies_transfer_failure() {
    let body = frame(chunk(json!([{"text":"done"}]), json!("STOP")));
    let (base, _requests) =
        crate::providers::tests::http::serve_stream(vec![(body, Duration::ZERO)], 100);
    let client = client(base, LlmOptions::default());
    let mut stream = client
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    stream.next().await.unwrap().unwrap();
    let error = stream.next().await.unwrap().err().unwrap();
    assert_eq!(error.kind(), crate::ErrorKind::Transport);
    assert!(error.source().is_some());
    assert!(stream.next().await.is_none());
}

/// Shared complete-response normalization includes every visible part and excludes thoughts.
#[test]
fn complete_mapping_uses_visible_text_parts() {
    let native: GenerationResponse = serde_json::from_value(chunk(
        json!([
            {"text":"private", "thought":true}, {"text":"Hello"}, {"text":"🙂"}
        ]),
        json!("STOP"),
    ))
    .unwrap();
    let response = map_response(native, false).unwrap();
    assert!(matches!(response.output, LlmOutput::Output(value) if value == "Hello🙂"));
}

/// Synthetic final-output progress stays private, while completed JSON uses the existing transform.
#[tokio::test]
async fn sdk_stream_hides_private_final_tool() {
    let body = frame(chunk(
        json!([{"functionCall":{"name":"__rath_final_output","args":{"answer":1}}}]),
        json!("STOP"),
    ));
    let (base, _requests) =
        crate::providers::tests::http::serve_content(200, "text/event-stream", body);
    let options = LlmOptions::default().with_output_schema(json!({"type":"object"}));
    let client = client(base, options);
    let mut stream = client
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    let LlmEvent::Completed { response } = stream.next().await.unwrap().unwrap() else {
        panic!("private tool escaped")
    };
    assert!(matches!(response.output, LlmOutput::Output(value) if value == json!({"answer":1})));
    assert!(stream.next().await.is_none());
}

/// Malformed SDK JSON is classified as decoding failure rather than empty completion.
#[tokio::test]
async fn sdk_stream_rejects_malformed_frame() {
    let (base, _requests) = crate::providers::tests::http::serve_content(
        200,
        "text/event-stream",
        "data: {\n\n".into(),
    );
    let client = client(base, LlmOptions::default());
    let mut stream = client
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    assert_eq!(
        stream.next().await.unwrap().err().unwrap().kind(),
        crate::ErrorKind::Deserialize
    );
    assert!(stream.next().await.is_none());
}

/// Invocation-owned stream controls cannot be overridden through native configuration.
#[tokio::test]
async fn rejects_reserved_stream_controls_before_io() {
    for key in ["stream", "stream_options"] {
        let options = LlmOptions::default().with_provider_config(json!({key:false}));
        let client = client("http://127.0.0.1:1".into(), options);
        let error = client
            .execute_stream(&[Message::user("hello")])
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), crate::ErrorKind::Validation);
    }
}

/// The SDK uses identical semantic generation payloads for execute and execute_stream.
#[tokio::test]
async fn sdk_stream_request_matches_complete_request() {
    let options = LlmOptions::default()
        .with_preamble("persona")
        .with_max_output_tokens(20)
        .with_tools(vec![ToolDefinition::new(
            "lookup".into(),
            "Lookup".into(),
            json!({"type":"object"}),
        )]);
    let native = chunk(json!([{"text":"done"}]), json!("STOP"));
    let (base, complete_requests) = crate::providers::tests::http::serve(200, native.clone());
    let complete_client = client(base, options.clone());
    complete_client
        .execute(&[Message::user("hello")])
        .await
        .unwrap();
    let (base, stream_requests) =
        crate::providers::tests::http::serve_content(200, "text/event-stream", frame(native));
    let stream_client = client(base, options);
    let mut stream = stream_client
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    while let Some(event) = stream.next().await {
        event.unwrap();
    }
    let complete_request = complete_requests.recv().unwrap();
    let stream_request = stream_requests.recv().unwrap();
    let body = |request: &str| {
        serde_json::from_str::<Value>(request.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    assert_eq!(body(&complete_request), body(&stream_request));
    assert!(complete_request.starts_with("POST /models/gemini-3.8-flash:generateContent "));
    assert!(
        stream_request.starts_with("POST /models/gemini-3.8-flash:streamGenerateContent?alt=sse ")
    );
}

/// Streaming and buffered calls restore parallel results from saved history and echo native IDs.
#[tokio::test]
async fn sdk_round_trips_native_tool_call_ids() {
    use crate::providers::fal::tests::http::{json as reply, serve};

    let native = chunk(
        json!([
            {"functionCall":{"name":"lookup","args":{"city":"Delhi"},"id":"lookup_0"},"thoughtSignature":"sig1"},
            {"functionCall":{"name":"lookup","args":{"city":"Mumbai"},"id":"native:/é=2"}},
            {"functionCall":{"name":"lookup","args":{"city":"Chennai"}}}
        ]),
        json!("STOP"),
    );
    let done = chunk(json!([{"text":"done"}]), json!("STOP"));
    let (base, requests) = serve(vec![
        reply(native.clone()),
        (200, "text/event-stream", frame(native)),
        reply(done.clone()),
        (200, "text/event-stream", frame(done.clone())),
        reply(done.clone()),
        (200, "text/event-stream", frame(done)),
    ]);
    let options = LlmOptions::default()
        .with_tools(vec![ToolDefinition::new(
            "lookup".into(),
            "Lookup".into(),
            json!({"type":"object"}),
        )])
        .with_tool_choice(ToolChoice::Required);
    let mut backend = client(base.clone(), options);
    backend.url.base_url = Some(base);
    let client = LlmClient::from_backend(backend);
    let user = [Message::user("look up these cities")];
    let response = client.execute(&user).await.unwrap();
    let LlmOutput::ToolCalls { calls, .. } = response.output else {
        panic!("expected tool calls");
    };
    assert_eq!(calls[2].id, "lookup_2");
    assert_ne!(calls[0].id, "lookup_0");
    let mut stream = client.execute_stream(&user).await.unwrap();
    for (idx, call) in calls.iter().enumerate() {
        assert!(matches!(
            stream.next().await.unwrap().unwrap(),
            LlmEvent::ToolCallDelta { index, id, .. } if index == idx && id.as_deref() == Some(call.id.as_str())
        ));
    }
    let LlmEvent::Completed { response } = stream.next().await.unwrap().unwrap() else {
        panic!("expected completed");
    };
    let LlmOutput::ToolCalls {
        calls: streamed, ..
    } = response.output
    else {
        panic!("expected streamed tool calls");
    };
    assert_eq!(
        serde_json::to_value(&calls).unwrap(),
        serde_json::to_value(streamed).unwrap()
    );
    let results = calls
        .iter()
        .map(|call| Message::tool_output(call.id.clone(), "{}"))
        .collect::<Vec<_>>();
    let mut history = Vec::from(user);
    let mut assistant = Message::assistant("");
    assistant.role = Role::AssistantToolCalls { calls };
    history.push(assistant);
    history.extend(results);
    let history: Vec<Message> =
        serde_json::from_slice(&serde_json::to_vec(&history).unwrap()).unwrap();

    let tagged = || client.with_provider_header("X-Work", "replay").unwrap();
    for annotated in [false, true] {
        let mut stream = if annotated {
            tagged().execute(&history).await.unwrap();
            tagged().execute_stream(&history).await.unwrap()
        } else {
            client.execute(&history).await.unwrap();
            client.execute_stream(&history).await.unwrap()
        };
        while let Some(event) = stream.next().await {
            event.unwrap();
        }
    }
    assert_claude_replays_tool_ids(&history).await;

    let wires: Vec<_> = requests.try_iter().collect();
    assert_eq!(wires.len(), 6);
    for (idx, wire) in wires.iter().enumerate() {
        let (headers, body) = wire.split_once("\r\n\r\n").unwrap();
        assert_eq!(headers.contains("x-work: replay"), idx >= 4);
        let request: Value = serde_json::from_str(body).unwrap();
        assert_eq!(
            request["toolConfig"]["functionCallingConfig"]["mode"],
            "ANY"
        );
        assert!(
            request["toolConfig"]
                .get("function_calling_config")
                .is_none()
        );
        if idx >= 2 {
            assert_replayed_tool_calls(&request);
        }
    }
}

/// Checks the three results share a turn and only native IDs appear on the wire.
fn assert_replayed_tool_calls(request: &Value) {
    let messages = request["contents"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[2]["role"], "user");
    assert_eq!(messages[2]["parts"].as_array().unwrap().len(), 3);
    for (index, expected) in [Some("lookup_0"), Some("native:/é=2"), None]
        .into_iter()
        .enumerate()
    {
        for (turn, field) in [(1, "functionCall"), (2, "functionResponse")] {
            let part = &messages[turn]["parts"][index][field];
            assert_eq!(part["name"], "lookup");
            assert_eq!(part.get("id").and_then(Value::as_str), expected);
        }
    }
    assert_eq!(messages[1]["parts"][0]["thoughtSignature"], "sig1");
}

/// Sends the same saved history through Claude and checks matching, valid wire IDs.
async fn assert_claude_replays_tool_ids(history: &[Message]) {
    let (base, requests) = crate::providers::tests::http::serve(
        200,
        json!({"content":[{"type":"text","text":"done"}],"stop_reason":"end_turn"}),
    );
    let mut url = crate::catalog::fixture_url("anthropic:///claude-sonnet-4-6").unwrap();
    url.api_key = Some("fixture-key".into());
    url.base_url = Some(base);
    crate::providers::create_llm_client(&url, LlmOptions::default())
        .unwrap()
        .execute(history)
        .await
        .unwrap();
    let request = requests.try_recv().unwrap();
    let (_, body) = request.split_once("\r\n\r\n").unwrap();
    let request: Value = serde_json::from_str(body).unwrap();
    let calls = request["messages"][1]["content"].as_array().unwrap();
    for (index, call) in calls.iter().enumerate() {
        let id = call["id"].as_str().unwrap();
        assert!(!id.is_empty());
        assert!(
            id.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
        );
        assert_eq!(
            request["messages"][index + 2]["content"][0]["tool_use_id"],
            id
        );
    }
    assert_eq!(calls.len(), 3);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
}

/// A private final-output call cannot be combined with an ordinary requested tool.
#[tokio::test]
async fn sdk_stream_rejects_mixed_final_tool() {
    let body = frame(chunk(
        json!([
            {"functionCall":{"name":"__rath_final_output","args":{"answer":1}}},
            {"functionCall":{"name":"lookup","args":{}}}
        ]),
        json!("STOP"),
    ));
    let (base, _requests) =
        crate::providers::tests::http::serve_content(200, "text/event-stream", body);
    let client = client(
        base,
        LlmOptions::default().with_output_schema(json!({"type":"object"})),
    );
    let mut stream = client
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    assert!(matches!(
        stream.next().await.unwrap().unwrap(),
        LlmEvent::ToolCallDelta { index: 1, .. }
    ));
    assert_eq!(
        stream.next().await.unwrap().err().unwrap().kind(),
        crate::ErrorKind::InvalidResponse
    );
    assert!(stream.next().await.is_none());
}

/// Annotated Gemini LLM calls use the same request bodies as the SDK and decode streamed completion.
#[tokio::test]
async fn header_dispatch_matches_sdk() {
    use crate::providers::fal::tests::http::{json as reply, serve};
    let native = chunk(json!([{"text":"hello"}]), json!("STOP"));
    let sse = (200, "text/event-stream", frame(native.clone()));
    let count = reply(json!({"totalTokens":7}));
    let (base, calls) = serve(vec![
        reply(native.clone()),
        reply(native),
        sse.clone(),
        sse,
        count.clone(),
        count.clone(),
        count.clone(),
        count,
    ]);
    let mut backend = client(
        base.clone(),
        LlmOptions::default().with_max_output_tokens(20),
    );
    backend.url.base_url = Some(base);
    let client = LlmClient::from_backend(backend);
    let messages = [Message::user("hello")];
    let tagged = || {
        client
            .with_provider_header("X-Work", "gemini-call")
            .unwrap()
    };
    let ordinary = client.execute(&messages).await.unwrap();
    let annotated = tagged().execute(&messages).await.unwrap();
    crate::providers::tests::http::assert_response_eq(&ordinary, &annotated);
    for mut stream in [
        client.execute_stream(&messages).await.unwrap(),
        tagged().execute_stream(&messages).await.unwrap(),
    ] {
        assert!(matches!(stream.next().await,Some(Ok(LlmEvent::TextDelta{text})) if text=="hello"));
        assert!(matches!(
            stream.next().await,
            Some(Ok(LlmEvent::Completed { .. }))
        ));
    }
    assert_eq!(
        client.count_tokens(&messages).await.unwrap(),
        tagged().count_tokens(&messages).await.unwrap()
    );
    assert_eq!(
        client.count_content_tokens("hello").await.unwrap(),
        tagged().count_content_tokens("hello").await.unwrap()
    );
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 8);
    for pair in wires.as_chunks::<2>().0 {
        let (first, body) = pair[0].split_once("\r\n\r\n").unwrap();
        let (second, other) = pair[1].split_once("\r\n\r\n").unwrap();
        assert_eq!(first.lines().next(), second.lines().next());
        assert!(!first.contains("x-work"));
        assert!(second.contains("x-work: gemini-call"));
        assert!(!other.contains("gemini-call"));
        assert_eq!(
            serde_json::from_str::<Value>(body).unwrap(),
            serde_json::from_str::<Value>(other).unwrap()
        );
    }
}
