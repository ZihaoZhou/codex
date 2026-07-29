use std::fs;
use std::path::Path;
use std::time::Duration;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use codex_rollout_trace::ExecutionStatus;
use codex_rollout_trace::InferenceCall;
use codex_rollout_trace::RolloutTrace;
use codex_rollout_trace::TokenUsage;
use opentelemetry::Context;
use opentelemetry::KeyValue;
use opentelemetry::trace::SpanBuilder;
use opentelemetry::trace::SpanId;
use opentelemetry::trace::SpanKind;
use opentelemetry::trace::Status;
use opentelemetry::trace::TraceContextExt;
use opentelemetry::trace::TraceId;
use opentelemetry::trace::Tracer;
use serde::Serialize;
use serde_json::Value;

use crate::context_from_w3c_trace_context;

const APPROX_BYTES_PER_TOKEN: u64 = 4;
const INFERENCE_CALL_ID_ATTRIBUTE: &str = "codex.inference.call.id";
const USAGE_PROVENANCE_ATTRIBUTE: &str = "codex.usage.provenance";

/// Counts the standard GenAI spans projected from a reduced Codex rollout trace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct RolloutTraceExportSummary {
    pub inference_calls: usize,
    pub exact_usage_calls: usize,
    pub estimated_usage_calls: usize,
    pub provider_hosted_tool_calls: usize,
}

/// Projects Codex's durable provider-attempt evidence into standard GenAI spans.
///
/// Each `InferenceCall` is one provider request attempt, including retries and
/// fallbacks. The stable call id is also used to make replay idempotent for OTLP
/// stores that key spans by trace/span identity.
pub fn export_rollout_trace<T: Tracer>(
    tracer: &T,
    trace: &RolloutTrace,
    bundle_root: &Path,
) -> RolloutTraceExportSummary
where
    T::Span: Send + Sync + 'static,
{
    let mut summary = RolloutTraceExportSummary::default();

    for inference in trace.inference_calls.values() {
        let usage = usage_evidence(trace, inference, bundle_root);
        let hosted_tool_calls = provider_hosted_web_search_calls(trace, inference, bundle_root);
        let parent_context = inference
            .parent_trace
            .as_ref()
            .and_then(context_from_w3c_trace_context)
            .unwrap_or_default();
        let mut attributes = inference_attributes(trace, inference, &usage);
        let status = execution_status(inference);
        if let Some(error_type) = error_type(&inference.execution.status) {
            attributes.push(KeyValue::new("error.type", error_type));
        }

        let mut builder = SpanBuilder::from_name(format!("chat {}", inference.model))
            .with_kind(SpanKind::Client)
            .with_start_time(unix_time(inference.execution.started_at_unix_ms))
            .with_end_time(inference_end_time(trace, inference))
            .with_span_id(stable_span_id(&inference.inference_call_id))
            .with_attributes(attributes)
            .with_status(status.clone());
        if !parent_context.span().span_context().is_valid() {
            builder = builder.with_trace_id(stable_trace_id(&trace.trace_id));
        }
        let inference_span = builder.start_with_context(tracer, &parent_context);
        let inference_context = Context::new().with_span(inference_span);

        for (ordinal, tool_call_id) in hosted_tool_calls.iter().enumerate() {
            let attributes = vec![
                KeyValue::new("gen_ai.operation.name", "execute_tool"),
                KeyValue::new("gen_ai.provider.name", inference.provider_name.clone()),
                KeyValue::new("gen_ai.tool.name", "web_search"),
                KeyValue::new("gen_ai.tool.type", "extension"),
                KeyValue::new("gen_ai.tool.call.id", tool_call_id.clone()),
                KeyValue::new(
                    INFERENCE_CALL_ID_ATTRIBUTE,
                    inference.inference_call_id.clone(),
                ),
            ];
            let span_key = format!(
                "{}/provider-hosted-web-search/{ordinal}/{tool_call_id}",
                inference.inference_call_id
            );
            let tool_span = SpanBuilder::from_name("execute_tool web_search")
                .with_kind(SpanKind::Internal)
                .with_start_time(unix_time(inference.execution.started_at_unix_ms))
                .with_end_time(inference_end_time(trace, inference))
                .with_span_id(stable_span_id(&span_key))
                .with_attributes(attributes)
                .with_status(status.clone())
                .start_with_context(tracer, &inference_context);
            Context::new()
                .with_span(tool_span)
                .span()
                .end_with_timestamp(inference_end_time(trace, inference));
        }
        inference_context
            .span()
            .end_with_timestamp(inference_end_time(trace, inference));

        summary.inference_calls = summary.inference_calls.saturating_add(1);
        match usage {
            UsageEvidence::Exact(_) => {
                summary.exact_usage_calls = summary.exact_usage_calls.saturating_add(1);
            }
            UsageEvidence::Estimated { .. } => {
                summary.estimated_usage_calls = summary.estimated_usage_calls.saturating_add(1);
            }
        }
        summary.provider_hosted_tool_calls = summary
            .provider_hosted_tool_calls
            .saturating_add(hosted_tool_calls.len());
    }

    summary
}

fn inference_attributes(
    trace: &RolloutTrace,
    inference: &InferenceCall,
    usage: &UsageEvidence,
) -> Vec<KeyValue> {
    let mut attributes = vec![
        KeyValue::new("gen_ai.operation.name", "chat"),
        KeyValue::new("gen_ai.provider.name", inference.provider_name.clone()),
        KeyValue::new("gen_ai.request.model", inference.model.clone()),
        KeyValue::new("gen_ai.conversation.id", trace.rollout_id.clone()),
        KeyValue::new(
            INFERENCE_CALL_ID_ATTRIBUTE,
            inference.inference_call_id.clone(),
        ),
        KeyValue::new(
            "codex.inference.execution.status",
            execution_status_name(&inference.execution.status),
        ),
    ];
    if let Some(response_model) = &inference.response_model {
        attributes.push(KeyValue::new(
            "gen_ai.response.model",
            response_model.clone(),
        ));
    }
    if let Some(response_id) = &inference.response_id {
        attributes.push(KeyValue::new("gen_ai.response.id", response_id.clone()));
    }
    if let Some(service_tier) = &inference.service_tier {
        let attribute = if inference.provider_name == "openai" {
            "openai.request.service_tier"
        } else {
            "codex.request.service_tier"
        };
        attributes.push(KeyValue::new(attribute, service_tier.clone()));
    }

    match usage {
        UsageEvidence::Exact(usage) => {
            attributes.extend([
                KeyValue::new(
                    "gen_ai.usage.input_tokens",
                    saturating_i64(usage.input_tokens),
                ),
                KeyValue::new(
                    "gen_ai.usage.cache_read.input_tokens",
                    saturating_i64(usage.cached_input_tokens),
                ),
                KeyValue::new(
                    "gen_ai.usage.cache_creation.input_tokens",
                    saturating_i64(usage.cache_write_input_tokens),
                ),
                KeyValue::new(
                    "gen_ai.usage.output_tokens",
                    saturating_i64(usage.output_tokens),
                ),
                KeyValue::new(
                    "gen_ai.usage.reasoning.output_tokens",
                    saturating_i64(usage.reasoning_output_tokens),
                ),
                KeyValue::new(USAGE_PROVENANCE_ATTRIBUTE, "provider"),
            ]);
        }
        UsageEvidence::Estimated {
            input_tokens,
            output_tokens,
            reasoning_output_tokens,
        } => {
            attributes.extend([
                KeyValue::new("gen_ai.usage.input_tokens", saturating_i64(*input_tokens)),
                KeyValue::new("gen_ai.usage.output_tokens", saturating_i64(*output_tokens)),
                KeyValue::new(
                    "gen_ai.usage.reasoning.output_tokens",
                    saturating_i64(*reasoning_output_tokens),
                ),
                KeyValue::new(USAGE_PROVENANCE_ATTRIBUTE, "byte_estimate"),
            ]);
        }
    }
    attributes
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum UsageEvidence {
    Exact(TokenUsage),
    Estimated {
        input_tokens: u64,
        output_tokens: u64,
        reasoning_output_tokens: u64,
    },
}

fn usage_evidence(
    trace: &RolloutTrace,
    inference: &InferenceCall,
    bundle_root: &Path,
) -> UsageEvidence {
    if let Some(usage) = &inference.usage {
        return UsageEvidence::Exact(usage.clone());
    }

    let request_bytes = inference
        .request_item_ids
        .iter()
        .filter_map(|item_id| trace.conversation_items.get(item_id))
        .filter_map(|item| serde_json::to_vec(item).ok())
        .fold(0_u64, |total, item| total.saturating_add(item.len() as u64))
        .saturating_add(request_metadata_bytes(trace, inference, bundle_root));
    let output_bytes = inference
        .response_item_ids
        .iter()
        .filter_map(|item_id| trace.conversation_items.get(item_id))
        .filter_map(|item| serde_json::to_vec(item).ok())
        .fold(0_u64, |total, item| total.saturating_add(item.len() as u64));
    let reasoning_bytes = inference
        .response_item_ids
        .iter()
        .filter_map(|item_id| trace.conversation_items.get(item_id))
        .filter(|item| item.kind == codex_rollout_trace::ConversationItemKind::Reasoning)
        .filter_map(|item| serde_json::to_vec(item).ok())
        .fold(0_u64, |total, item| total.saturating_add(item.len() as u64));

    UsageEvidence::Estimated {
        input_tokens: approx_tokens(request_bytes.max(1)),
        output_tokens: approx_tokens(output_bytes),
        reasoning_output_tokens: approx_tokens(reasoning_bytes),
    }
}

fn request_metadata_bytes(
    trace: &RolloutTrace,
    inference: &InferenceCall,
    bundle_root: &Path,
) -> u64 {
    let Some(raw_payload) = trace.raw_payloads.get(&inference.raw_request_payload_id) else {
        return inference
            .model
            .len()
            .saturating_add(inference.provider_name.len()) as u64;
    };
    let Ok(raw) = fs::read(bundle_root.join(&raw_payload.path)) else {
        return inference
            .model
            .len()
            .saturating_add(inference.provider_name.len()) as u64;
    };
    let Ok(mut payload) = serde_json::from_slice::<Value>(&raw) else {
        return raw.len() as u64;
    };
    if let Some(object) = payload.as_object_mut() {
        object.remove("input");
    }
    serde_json::to_vec(&payload)
        .map(|value| value.len() as u64)
        .unwrap_or(raw.len() as u64)
}

fn provider_hosted_web_search_calls(
    trace: &RolloutTrace,
    inference: &InferenceCall,
    bundle_root: &Path,
) -> Vec<String> {
    let Some(raw_payload_id) = &inference.raw_response_payload_id else {
        return Vec::new();
    };
    let Some(raw_payload) = trace.raw_payloads.get(raw_payload_id) else {
        return Vec::new();
    };
    let Ok(raw) = fs::read(bundle_root.join(&raw_payload.path)) else {
        return Vec::new();
    };
    let Ok(payload) = serde_json::from_slice::<Value>(&raw) else {
        return Vec::new();
    };
    let Some(output_items) = payload.get("output_items").and_then(Value::as_array) else {
        return Vec::new();
    };

    output_items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.get("type").and_then(Value::as_str) == Some("web_search_call"))
        .map(|(ordinal, item)| {
            item.get("id")
                .or_else(|| item.get("call_id"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("web-search-{ordinal}"))
        })
        .collect()
}

fn execution_status(inference: &InferenceCall) -> Status {
    match inference.execution.status {
        ExecutionStatus::Completed => Status::Ok,
        ExecutionStatus::Running => Status::Unset,
        ExecutionStatus::Failed => Status::error("provider request failed"),
        ExecutionStatus::Cancelled => Status::error("provider request cancelled"),
        ExecutionStatus::Aborted => Status::error("provider request aborted"),
    }
}

fn error_type(status: &ExecutionStatus) -> Option<&'static str> {
    match status {
        ExecutionStatus::Running | ExecutionStatus::Completed => None,
        ExecutionStatus::Failed => Some("provider_request_failed"),
        ExecutionStatus::Cancelled => Some("provider_request_cancelled"),
        ExecutionStatus::Aborted => Some("provider_request_aborted"),
    }
}

fn execution_status_name(status: &ExecutionStatus) -> &'static str {
    match status {
        ExecutionStatus::Running => "running",
        ExecutionStatus::Completed => "completed",
        ExecutionStatus::Failed => "failed",
        ExecutionStatus::Cancelled => "cancelled",
        ExecutionStatus::Aborted => "aborted",
    }
}

fn inference_end_time(trace: &RolloutTrace, inference: &InferenceCall) -> SystemTime {
    let end_ms = inference
        .execution
        .ended_at_unix_ms
        .or(trace.ended_at_unix_ms)
        .unwrap_or(inference.execution.started_at_unix_ms);
    unix_time(end_ms.max(inference.execution.started_at_unix_ms))
}

fn unix_time(unix_ms: i64) -> SystemTime {
    let millis = u64::try_from(unix_ms).unwrap_or(0);
    UNIX_EPOCH + Duration::from_millis(millis)
}

fn approx_tokens(bytes: u64) -> u64 {
    bytes.saturating_add(APPROX_BYTES_PER_TOKEN.saturating_sub(1)) / APPROX_BYTES_PER_TOKEN
}

fn saturating_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn stable_trace_id(value: &str) -> TraceId {
    let hex = value.replace('-', "");
    TraceId::from_hex(&hex).unwrap_or_else(|_| {
        let high = stable_hash(value, 0xcbf29ce484222325);
        let low = stable_hash(value, 0x84222325cbf29ce4);
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&high.to_be_bytes());
        bytes[8..].copy_from_slice(&low.to_be_bytes());
        TraceId::from_bytes(bytes)
    })
}

fn stable_span_id(value: &str) -> SpanId {
    let hex = value.replace('-', "");
    let candidate = hex.get(hex.len().saturating_sub(16)..).unwrap_or_default();
    SpanId::from_hex(candidate).unwrap_or_else(|_| {
        SpanId::from_bytes(stable_hash(value, 0xcbf29ce484222325).to_be_bytes())
    })
}

fn stable_hash(value: &str, seed: u64) -> u64 {
    value.as_bytes().iter().fold(seed, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

#[cfg(test)]
#[path = "rollout_trace_tests.rs"]
mod tests;
