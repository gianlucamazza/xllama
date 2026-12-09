#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Check the OpenAI chat format and generation-field contracts against a running LAN endpoint."""

import argparse
import json

import openai


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="console URL including /v1")
    parser.add_argument("model", help="installed chat model ID")
    args = parser.parse_args()
    with openai.OpenAI(
        base_url=args.base_url, api_key="local", timeout=180, max_retries=0
    ) as client:
        request = {
            "model": args.model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": 0,
            "max_completion_tokens": 32,
        }
        for options in (
            {},
            {"response_format": {"type": "text"}},
            {"extra_body": {"response_format": None}},
            {"n": 1, "logprobs": False, "top_logprobs": 0,
             "presence_penalty": 0, "frequency_penalty": 0},
            {"extra_body": dict.fromkeys(("n", "logprobs", "top_logprobs",
                                          "presence_penalty", "frequency_penalty"))},
        ):
            completion = client.chat.completions.create(**request, **options)
            if not completion.choices or completion.choices[0].message.role != "assistant":
                raise ValueError("expected an assistant completion")
        # Structured output (#1169): the reply is the JSON text, streamed or
        # not, and holds the schema's required keys when it ended on its own.
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
            "required": ["city", "country"],
        }
        json_request = dict(
            request,
            messages=[{"role": "user", "content": "Name the capital of Italy and its country."}],
            max_completion_tokens=128,
        )
        for response_format, required in (
            ({"type": "json_object"}, ()),
            ({"type": "json_schema",
              "json_schema": {"name": "capital", "strict": True, "schema": schema}},
             ("city", "country")),
        ):
            for stream in (False, True):
                content, finish = "", None
                if stream:
                    for chunk in client.chat.completions.create(
                        **json_request, stream=True, response_format=response_format
                    ):
                        if chunk.choices:
                            content += chunk.choices[0].delta.content or ""
                            finish = chunk.choices[0].finish_reason or finish
                else:
                    completion = client.chat.completions.create(
                        **json_request, response_format=response_format
                    )
                    content = completion.choices[0].message.content or ""
                    finish = completion.choices[0].finish_reason
                label = f"{response_format['type']} stream={stream}"
                if finish != "stop":
                    raise ValueError(f"{label}: finish_reason {finish!r}, expected stop")
                reply = json.loads(content)
                if not isinstance(reply, dict):
                    raise ValueError(f"{label}: reply is not a JSON object: {content!r}")
                missing = [key for key in required if key not in reply]
                if missing:
                    raise ValueError(f"{label}: missing required keys {missing}: {content!r}")
                print(f"ok {label}: {content}")
        # The nonexistent model proves validation precedes model lookup.
        request["model"] = "xllama-missing-format-test-model"
        for invalid, code, param in (
            ({"type": "text", "schema": {}}, "unsupported_response_format", "response_format"),
            ({"type": "unknown"}, "unsupported_response_format", "response_format"),
            ({"type": 0}, "unsupported_response_format", "response_format"),
            ({}, "unsupported_response_format", "response_format"),
            ([], "unsupported_response_format", "response_format"),
            ("text", "unsupported_response_format", "response_format"),
            ({"type": "json_object", "schema": {}}, "unsupported_response_format",
             "response_format"),
            ({"type": "json_schema", "json_schema": {"name": "result"}}, "invalid_value",
             "response_format.json_schema.schema"),
            ({"type": "json_schema", "json_schema": {"schema": {}, "strict": "yes"}},
             "invalid_value", "response_format.json_schema.strict"),
            ({"type": "json_schema",
              "json_schema": {"schema": {"$ref": "#/definitions/missing"}}},
             "invalid_json_schema", "response_format"),
        ):
            # extra_body sends the invalid cases verbatim.
            try:
                client.chat.completions.create(
                    **request, stream=True, extra_body={"response_format": invalid}
                )
            except openai.BadRequestError as exc:
                if exc.code != code or exc.param != param:
                    raise ValueError(f"unexpected error for {invalid!r}: {exc}") from exc
            else:
                raise ValueError(f"expected HTTP 400 for {invalid!r}")
        for field, value in (
            ("n", 2), ("n", True), ("logprobs", True), ("logprobs", 0),
            ("top_logprobs", 3), ("presence_penalty", -0.5),
            ("frequency_penalty", "0"), ("max_reasoning_tokens", 32),
        ):
            for stream in (False, True):
                try:
                    client.chat.completions.create(
                        **request, stream=stream, extra_body={field: value}
                    )
                except openai.BadRequestError as exc:
                    if exc.code != "unsupported_openai_generation_field" or exc.param != field:
                        raise ValueError(f"unexpected error for {field}: {exc}") from exc
                else:
                    raise ValueError(f"expected HTTP 400 for {field}={value!r}")
    print(f"PASS openai-python {openai.__version__}: chat format, structured output and "
          "generation fields")


if __name__ == "__main__":
    main()
