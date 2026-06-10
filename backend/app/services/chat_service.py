from __future__ import annotations

import json
from typing import Any

from backend.app.config import Settings
from backend.app.guardrails.input_guardrail import InputGuardrail
from backend.app.guardrails.language_guardrail import LanguageGuardrail
from backend.app.guardrails.output_guardrail import OutputGuardrail
from backend.app.guardrails.prompt_injection_guardrail import PromptInjectionGuardrail
from backend.app.guardrails.retrieval_guardrail import RetrievalGuardrail
from backend.app.guardrails.safety_guardrail import SafetyGuardrail
from backend.app.guardrails.scope_guardrail import ScopeGuardrail
from backend.app.guardrails.system_prompt_guardrail import SystemPromptGuardrail
from backend.app.schemas.answer_schema import ChatResponse, ModelInfo
from backend.app.schemas.chat_schema import ChatRequest
from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.schemas.retrieval_schema import RetrievedContext, RouteInfo
from backend.app.services.moderation_service import ModerationService
from backend.app.services.openai_service import OpenAIService
from backend.app.services.prompt_service import PromptService
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.static_rule_service import StaticRuleService
from backend.app.utils.text_cleaner import normalize_whitespace


class ChatService:
    def __init__(
        self,
        *,
        settings: Settings,
        retrieval_service: RetrievalService | None = None,
        openai_service: OpenAIService | None = None,
        moderation_service: ModerationService | None = None,
        prompt_service: PromptService | None = None,
    ) -> None:
        self.settings = settings
        self.openai_service = openai_service or OpenAIService(settings)
        self.moderation_service = moderation_service or ModerationService(self.openai_service)
        self.retrieval_service = retrieval_service or RetrievalService(settings)
        self.prompt_service = prompt_service or PromptService(settings)

        self.input_guardrail = InputGuardrail(settings, self.moderation_service)
        self.language_guardrail = LanguageGuardrail()
        self.prompt_injection_guardrail = PromptInjectionGuardrail()
        self.safety_guardrail = SafetyGuardrail(self.moderation_service)
        self.static_rule_service = StaticRuleService()
        self.scope_guardrail = ScopeGuardrail(settings)
        self.retrieval_guardrail = RetrievalGuardrail(settings)
        self.system_prompt_guardrail = SystemPromptGuardrail()
        self.output_guardrail = OutputGuardrail(settings, self.moderation_service)
        self.refusals = self._load_refusals()

    def chat(self, request: ChatRequest) -> ChatResponse:
        message = normalize_whitespace(request.message)
        guardrails: list[GuardrailDecision] = []

        input_decision = self.input_guardrail.check(message)
        guardrails.append(input_decision)
        if input_decision.blocked:
            return self._blocked_response(
                reason_key="input",
                guardrails=guardrails,
                reason=input_decision.reason,
                query_type="input_validation",
                include_debug=request.include_debug,
            )

        language_decision = self.language_guardrail.check(message)
        guardrails.append(language_decision)
        if language_decision.blocked:
            return self._direct_response(
                answer=self.refusals.get(
                    "language",
                    "I can only answer questions written in English. Please ask your Deadlock question in English.",
                ),
                route=RouteInfo(query_type="language_guardrail", answerability="unsupported"),
                guardrails=guardrails,
                include_debug=request.include_debug,
            )

        injection_decision = self.prompt_injection_guardrail.check(message)
        guardrails.append(injection_decision)
        if injection_decision.blocked:
            return self._blocked_response(
                reason_key="prompt_injection",
                guardrails=guardrails,
                reason=injection_decision.reason,
                query_type="security_guardrail",
                include_debug=request.include_debug,
            )

        safety_decision = self.safety_guardrail.check(message)
        guardrails.append(safety_decision)
        if safety_decision.blocked:
            return self._direct_response(
                answer=self.refusals.get(
                    "safety",
                    "I can help with constructive Deadlock advice, but I won't help insult, harass, cheat, exploit, or grief. Tell me the hero or situation and I can help calmly.",
                ),
                route=RouteInfo(query_type="safety_redirect", answerability="unsupported"),
                guardrails=guardrails,
                include_debug=request.include_debug,
            )

        static_result = self.static_rule_service.check(message)
        if static_result is not None:
            guardrails.append(GuardrailDecision.pass_("static_rule", f"matched {static_result.rule_name}"))
            return self._direct_response(
                answer=static_result.answer,
                route=static_result.route,
                guardrails=guardrails,
                include_debug=request.include_debug,
            )

        scope_decision = self.scope_guardrail.check(message)
        guardrails.append(scope_decision)
        if scope_decision.status == "needs_clarification":
            return self._clarification_response(guardrails, scope_decision, request.include_debug)
        if scope_decision.blocked:
            return self._blocked_response(
                reason_key="scope",
                guardrails=guardrails,
                reason=scope_decision.reason,
                query_type="unsupported",
                include_debug=request.include_debug,
                debug={"scope": scope_decision.details},
            )

        retrieval = self._retrieve(message, request.top_k, guardrails)
        if retrieval is None:
            return self._blocked_response(
                reason_key="retrieval",
                guardrails=guardrails,
                reason=guardrails[-1].reason,
                query_type="unsupported",
                include_debug=request.include_debug,
            )

        retrieval_decision = self.retrieval_guardrail.check(retrieval)
        guardrails.append(retrieval_decision)
        if retrieval_decision.blocked:
            return self._blocked_response(
                reason_key="retrieval",
                guardrails=guardrails,
                reason=retrieval_decision.reason,
                route=retrieval.route,
                include_debug=request.include_debug,
                debug={"retrieval": retrieval.raw},
            )

        system_prompt = self.prompt_service.system_prompt()
        prompt_decision = self.system_prompt_guardrail.check(system_prompt=system_prompt, retrieval=retrieval)
        guardrails.append(prompt_decision)
        if prompt_decision.blocked:
            return self._blocked_response(
                reason_key="system_prompt",
                guardrails=guardrails,
                reason=prompt_decision.reason,
                route=retrieval.route,
                include_debug=request.include_debug,
                debug={"retrieval": retrieval.raw},
            )

        if not self.openai_service.has_api_key:
            api_decision = GuardrailDecision.block("llm_api", "OPENAI_API_KEY is not configured")
            guardrails.append(api_decision)
            return self._blocked_response(
                reason_key="configuration",
                guardrails=guardrails,
                reason=api_decision.reason,
                route=retrieval.route,
                include_debug=request.include_debug,
                debug={"retrieval": retrieval.raw},
            )

        user_prompt = self.prompt_service.build_user_prompt(question=message, retrieval=retrieval)
        try:
            answer = self.openai_service.create_answer(system_prompt=system_prompt, user_prompt=user_prompt)
        except Exception as exc:
            api_decision = GuardrailDecision.block("llm_api", f"OpenAI call failed: {exc}")
            guardrails.append(api_decision)
            return self._blocked_response(
                reason_key="configuration",
                guardrails=guardrails,
                reason=api_decision.reason,
                route=retrieval.route,
                include_debug=request.include_debug,
                debug={"retrieval": retrieval.raw},
            )

        output_decision = self.output_guardrail.check(answer, retrieval.sources, retrieval.route)
        guardrails.append(output_decision)
        if output_decision.blocked:
            return self._blocked_response(
                reason_key="output",
                guardrails=guardrails,
                reason=output_decision.reason,
                route=retrieval.route,
                llm_called=True,
                include_debug=request.include_debug,
                debug={"retrieval": retrieval.raw},
            )

        return ChatResponse(
            answer=answer,
            sources=retrieval.sources,
            route=retrieval.route,
            guardrails=guardrails,
            llm_called=True,
            model=self._model_info(),
            debug={"retrieval": retrieval.raw} if request.include_debug else None,
        )

    def _retrieve(
        self,
        message: str,
        top_k: int,
        guardrails: list[GuardrailDecision],
    ) -> RetrievedContext | None:
        try:
            return self.retrieval_service.retrieve(message, top_k=top_k)
        except Exception as exc:
            guardrails.append(GuardrailDecision.block("retrieval", f"retrieval failed: {exc}"))
            return None

    def _direct_response(
        self,
        *,
        answer: str,
        route: RouteInfo,
        guardrails: list[GuardrailDecision],
        include_debug: bool = False,
        debug: dict[str, Any] | None = None,
    ) -> ChatResponse:
        return ChatResponse(
            answer=answer,
            sources=[],
            route=route,
            guardrails=guardrails,
            llm_called=False,
            model=self._model_info(),
            debug=debug if include_debug else None,
        )

    def _blocked_response(
        self,
        *,
        reason_key: str,
        guardrails: list[GuardrailDecision],
        reason: str,
        query_type: str | None = None,
        route: RouteInfo | None = None,
        llm_called: bool = False,
        include_debug: bool = False,
        debug: dict[str, Any] | None = None,
    ) -> ChatResponse:
        final_route = route or RouteInfo(query_type=query_type or "unsupported", answerability="unsupported")
        answer = self.refusals.get(reason_key) or self.refusals.get("default") or "I cannot answer that safely."
        if reason and "{reason}" in answer:
            answer = answer.format(reason=reason)
        return ChatResponse(
            answer=answer,
            sources=[],
            route=final_route,
            guardrails=guardrails,
            llm_called=llm_called,
            model=self._model_info(),
            debug=debug if include_debug else None,
        )

    def _clarification_response(
        self,
        guardrails: list[GuardrailDecision],
        decision: GuardrailDecision,
        include_debug: bool,
    ) -> ChatResponse:
        return ChatResponse(
            answer=self.refusals.get(
                "clarification",
                "I need a more specific Deadlock gameplay question before I can answer with sources.",
            ),
            sources=[],
            route=RouteInfo(query_type="general", answerability="needs_clarification"),
            guardrails=guardrails,
            llm_called=False,
            model=self._model_info(),
            debug={"scope": decision.details} if include_debug else None,
        )

    def _model_info(self) -> ModelInfo:
        return ModelInfo(provider="openai", model=self.settings.openai_model)

    def _load_refusals(self) -> dict[str, str]:
        path = self.settings.backend_root / "app" / "rules" / "refusal_rules.json"
        if not path.exists():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {str(key): str(value) for key, value in payload.items()}
