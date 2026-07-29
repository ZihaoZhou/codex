use codex_rollout_trace::RawPayloadKind;
use codex_rollout_trace::RawTraceEventPayload;
use codex_rollout_trace::RolloutTrace;
use codex_rollout_trace::TraceWriter;
use codex_rollout_trace::replay_bundle;
use opentelemetry::Value;
use opentelemetry::trace::SpanId;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::trace::InMemorySpanExporter;
use opentelemetry_sdk::trace::SdkTracerProvider;
use pretty_assertions::assert_eq;
use tempfile::tempdir;

use super::RolloutTraceExportSummary;
use super::export_rollout_trace;

#[test]
fn rollout_trace_projects_attempt_usage_and_provider_hosted_search() {
    let temp = tempdir().expect("temporary bundle");
    let trace = write_trace_bundle(temp.path());

    let exporter = InMemorySpanExporter::default();
    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let tracer = provider.tracer("rollout-trace-test");
    let summary = export_rollout_trace(&tracer, &trace, temp.path());
    provider.force_flush().expect("flush spans");

    assert_eq!(
        summary,
        RolloutTraceExportSummary {
            inference_calls: 2,
            exact_usage_calls: 1,
            estimated_usage_calls: 1,
            provider_hosted_tool_calls: 1,
        }
    );
    let mut spans = exporter.get_finished_spans().expect("finished spans");
    spans.sort_by(|left, right| left.name.cmp(&right.name));
    assert_eq!(spans.len(), 3);

    let exact = spans
        .iter()
        .find(|span| {
            attribute(span, "codex.inference.call.id")
                == Some("11111111-1111-1111-1111-111111111111")
        })
        .expect("exact inference span");
    assert_eq!(exact.name.as_ref(), "chat gpt-request");
    assert_eq!(
        attribute(exact, "gen_ai.response.model"),
        Some("gpt-response")
    );
    assert_eq!(
        integer_attribute(exact, "gen_ai.usage.input_tokens"),
        Some(100)
    );
    assert_eq!(
        integer_attribute(exact, "gen_ai.usage.cache_read.input_tokens"),
        Some(40)
    );
    assert_eq!(
        integer_attribute(exact, "gen_ai.usage.cache_creation.input_tokens"),
        Some(5)
    );
    assert_eq!(
        integer_attribute(exact, "gen_ai.usage.reasoning.output_tokens"),
        Some(7)
    );
    assert_eq!(attribute(exact, "codex.usage.provenance"), Some("provider"));
    assert_eq!(
        exact.span_context.span_id(),
        SpanId::from_hex("1111111111111111").expect("span id")
    );

    let estimated = spans
        .iter()
        .find(|span| {
            attribute(span, "codex.inference.call.id")
                == Some("22222222-2222-2222-2222-222222222222")
        })
        .expect("estimated inference span");
    assert_eq!(
        attribute(estimated, "codex.usage.provenance"),
        Some("byte_estimate")
    );
    assert!(
        integer_attribute(estimated, "gen_ai.usage.input_tokens").is_some_and(|tokens| tokens > 0)
    );
    assert!(
        integer_attribute(estimated, "gen_ai.usage.output_tokens").is_some_and(|tokens| tokens > 0)
    );

    let search = spans
        .iter()
        .find(|span| span.name.as_ref() == "execute_tool web_search")
        .expect("provider-hosted search span");
    assert_eq!(attribute(search, "gen_ai.tool.call.id"), Some("ws-1"));
    assert_eq!(attribute(search, "gen_ai.tool.type"), Some("extension"));
}

fn write_trace_bundle(bundle_root: &std::path::Path) -> RolloutTrace {
    let writer = TraceWriter::create(
        bundle_root,
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa".to_string(),
        "rollout".to_string(),
        "thread".to_string(),
    )
    .expect("trace writer");
    writer
        .append(RawTraceEventPayload::RolloutStarted {
            trace_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa".to_string(),
            root_thread_id: "thread".to_string(),
        })
        .expect("rollout start");
    writer
        .append(RawTraceEventPayload::ThreadStarted {
            thread_id: "thread".to_string(),
            agent_path: "/root".to_string(),
            metadata_payload: None,
        })
        .expect("thread start");
    writer
        .append(RawTraceEventPayload::CodexTurnStarted {
            codex_turn_id: "turn".to_string(),
            thread_id: "thread".to_string(),
        })
        .expect("turn start");

    let request = writer
        .write_json_payload(
            RawPayloadKind::InferenceRequest,
            &serde_json::json!({
                "model": "gpt-request",
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "hello"}
                ]}],
                "tools": [{"type": "web_search"}]
            }),
        )
        .expect("request payload");
    writer
        .append(RawTraceEventPayload::InferenceStarted {
            inference_call_id: "11111111-1111-1111-1111-111111111111".to_string(),
            thread_id: "thread".to_string(),
            codex_turn_id: "turn".to_string(),
            model: "gpt-request".to_string(),
            provider_name: "openai".to_string(),
            service_tier: Some("priority".to_string()),
            parent_trace: None,
            request_payload: request,
        })
        .expect("exact inference start");
    let response = writer
        .write_json_payload(
            RawPayloadKind::InferenceResponse,
            &serde_json::json!({
                "response_id": "resp-1",
                "response_model": "gpt-response",
                "token_usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 40,
                    "cache_write_input_tokens": 5,
                    "output_tokens": 20,
                    "reasoning_output_tokens": 7
                },
                "output_items": [
                    {"type": "web_search_call", "id": "ws-1", "status": "completed"},
                    {"type": "message", "role": "assistant", "content": [
                        {"type": "output_text", "text": "answer"}
                    ]}
                ]
            }),
        )
        .expect("response payload");
    writer
        .append(RawTraceEventPayload::InferenceCompleted {
            inference_call_id: "11111111-1111-1111-1111-111111111111".to_string(),
            response_model: Some("gpt-response".to_string()),
            response_id: Some("resp-1".to_string()),
            upstream_request_id: Some("req-1".to_string()),
            response_payload: response,
        })
        .expect("exact inference end");

    let estimated_request = writer
        .write_json_payload(
            RawPayloadKind::InferenceRequest,
            &serde_json::json!({
                "model": "gpt-estimated",
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "hello again"}
                ]}]
            }),
        )
        .expect("estimated request payload");
    writer
        .append(RawTraceEventPayload::InferenceStarted {
            inference_call_id: "22222222-2222-2222-2222-222222222222".to_string(),
            thread_id: "thread".to_string(),
            codex_turn_id: "turn".to_string(),
            model: "gpt-estimated".to_string(),
            provider_name: "openai".to_string(),
            service_tier: None,
            parent_trace: None,
            request_payload: estimated_request,
        })
        .expect("estimated inference start");
    let estimated_response = writer
        .write_json_payload(
            RawPayloadKind::InferenceResponse,
            &serde_json::json!({
                "response_id": "resp-2",
                "output_items": [
                    {"type": "reasoning", "summary": [
                        {"type": "summary_text", "text": "thinking"}
                    ]},
                    {"type": "message", "role": "assistant", "content": [
                        {"type": "output_text", "text": "estimated answer"}
                    ]}
                ]
            }),
        )
        .expect("estimated response payload");
    writer
        .append(RawTraceEventPayload::InferenceCompleted {
            inference_call_id: "22222222-2222-2222-2222-222222222222".to_string(),
            response_model: None,
            response_id: Some("resp-2".to_string()),
            upstream_request_id: None,
            response_payload: estimated_response,
        })
        .expect("estimated inference end");
    drop(writer);

    replay_bundle(bundle_root).expect("replay trace")
}

fn attribute<'a>(span: &'a opentelemetry_sdk::trace::SpanData, key: &str) -> Option<&'a str> {
    span.attributes
        .iter()
        .find(|attribute| attribute.key.as_str() == key)
        .and_then(|attribute| match &attribute.value {
            Value::String(value) => Some(value.as_ref()),
            _ => None,
        })
}

fn integer_attribute(span: &opentelemetry_sdk::trace::SpanData, key: &str) -> Option<i64> {
    span.attributes
        .iter()
        .find(|attribute| attribute.key.as_str() == key)
        .and_then(|attribute| match attribute.value {
            Value::I64(value) => Some(value),
            _ => None,
        })
}
