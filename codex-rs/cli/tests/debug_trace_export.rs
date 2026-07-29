use std::path::Path;

use anyhow::Result;
use codex_rollout_trace::RawPayloadKind;
use codex_rollout_trace::RawTraceEventPayload;
use codex_rollout_trace::TraceWriter;
use predicates::str::contains;
use tempfile::TempDir;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::method;
use wiremock::matchers::path;

fn codex_command(codex_home: &Path) -> Result<assert_cmd::Command> {
    let mut command = assert_cmd::Command::new(codex_utils_cargo_bin::cargo_bin("codex")?);
    command
        .env("CODEX_HOME", codex_home)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");
    Ok(command)
}

fn write_trace_bundle(bundle: &Path) -> Result<()> {
    let writer = TraceWriter::create(
        bundle,
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa".to_string(),
        "rollout".to_string(),
        "thread".to_string(),
    )?;
    writer.append(RawTraceEventPayload::RolloutStarted {
        trace_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa".to_string(),
        root_thread_id: "thread".to_string(),
    })?;
    writer.append(RawTraceEventPayload::ThreadStarted {
        thread_id: "thread".to_string(),
        agent_path: "root".to_string(),
        metadata_payload: None,
    })?;
    writer.append(RawTraceEventPayload::CodexTurnStarted {
        codex_turn_id: "turn".to_string(),
        thread_id: "thread".to_string(),
    })?;
    let request = writer.write_json_payload(
        RawPayloadKind::InferenceRequest,
        &serde_json::json!({
            "model": "gpt-test",
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "hello"}
            ]}]
        }),
    )?;
    writer.append(RawTraceEventPayload::InferenceStarted {
        inference_call_id: "11111111-1111-1111-1111-111111111111".to_string(),
        thread_id: "thread".to_string(),
        codex_turn_id: "turn".to_string(),
        model: "gpt-test".to_string(),
        provider_name: "openai".to_string(),
        service_tier: None,
        parent_trace: None,
        request_payload: request,
    })?;
    let response = writer.write_json_payload(
        RawPayloadKind::InferenceResponse,
        &serde_json::json!({
            "response_id": "resp-1",
            "response_model": "gpt-test",
            "token_usage": {
                "input_tokens": 10,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "output_tokens": 2,
                "reasoning_output_tokens": 0
            },
            "output_items": []
        }),
    )?;
    writer.append(RawTraceEventPayload::InferenceCompleted {
        inference_call_id: "11111111-1111-1111-1111-111111111111".to_string(),
        response_model: Some("gpt-test".to_string()),
        response_id: Some("resp-1".to_string()),
        upstream_request_id: Some("req-1".to_string()),
        response_payload: response,
    })?;
    Ok(())
}

fn trace_export_command(
    codex_home: &Path,
    bundle: &Path,
    endpoint: &str,
) -> Result<assert_cmd::Command> {
    let mut command = codex_command(codex_home)?;
    command.args([
        "debug",
        "trace-export",
        "-c",
        &format!(
            r#"otel.trace_exporter={{ otlp-http = {{ endpoint = "{endpoint}", protocol = "binary" }} }}"#
        ),
    ]);
    command.arg(bundle);
    Ok(command)
}

#[test]
fn trace_export_fails_when_otlp_delivery_fails() -> Result<()> {
    let codex_home = TempDir::new()?;
    let bundle = TempDir::new()?;
    write_trace_bundle(bundle.path())?;

    trace_export_command(
        codex_home.path(),
        bundle.path(),
        "http://127.0.0.1:1/v1/traces",
    )?
    .assert()
    .failure()
    .stderr(contains("failed to export rollout trace"));

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn trace_export_prints_summary_after_successful_delivery() -> Result<()> {
    let collector = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/traces"))
        .respond_with(
            ResponseTemplate::new(200).insert_header("content-type", "application/x-protobuf"),
        )
        .expect(1)
        .mount(&collector)
        .await;
    let codex_home = TempDir::new()?;
    let bundle = TempDir::new()?;
    write_trace_bundle(bundle.path())?;

    trace_export_command(
        codex_home.path(),
        bundle.path(),
        &format!("{}/v1/traces", collector.uri()),
    )?
    .assert()
    .success()
    .stdout(contains(
        r#""inference_calls":1,"exact_usage_calls":1,"estimated_usage_calls":0"#,
    ));

    Ok(())
}
