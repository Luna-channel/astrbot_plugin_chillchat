import contextvars
from typing import Any

from astrbot.api import logger
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, register

# 当前协程请求上下文的裁剪计划：(effective_max, effective_ratio, system_prompt_prefix) 或 None（跳过裁剪）
_CURRENT_TRIM_PLAN: contextvars.ContextVar[tuple[int, float, str] | None] = (
    contextvars.ContextVar("chillchat_current_trim_plan", default=None)
)

# 与 BetaCore / GeminiRelayFix 约定的共享发送层有序管线（priority 越小越先执行：BetaCore=10，ChillChat=20，GeminiRelayFix=30）
_PIPELINE_ATTR = "_astrbot_payload_pipeline"
_ORIG_FN_ATTR = "_astrbot_payload_orig_fn"
_DISPATCHER_ATTR = "_astrbot_payload_dispatcher"
_CHILLCHAT_HOOK_KEY = "chillchat_payload_trim"
_CHILLCHAT_HOOK_PRIORITY = 20


@register("chillchat", "柯尔", "上下文字符数裁剪插件（多档位）", "1.2.1")
class ChillChat(Star):
    def __init__(self, context: Context, config: dict):
        super().__init__(context, config)
        # 基础设置
        basic = config.get("basic_settings") or {}
        self.max_chars = self._safe_int(basic.get("max_chars"), 8000)
        self.trim_target_ratio = self._safe_ratio(
            basic.get("trim_target_ratio"), 0.7
        )
        self.apply_to = str(basic.get("apply_to", "private")).lower()
        if self.apply_to not in ("private", "group", "all"):
            self.apply_to = "private"
        self.trim_mode = str(basic.get("trim_mode", "payload_only")).lower()
        if self.trim_mode not in ("payload_only", "in_place"):
            self.trim_mode = "payload_only"
        self.enable_tool_excerpt = bool(basic.get("enable_tool_excerpt", True))
        self.tool_excerpt_max_chars = max(
            0, self._safe_int(basic.get("tool_excerpt_max_chars"), 500)
        )
        # VIP设置
        vip = config.get("vip_settings") or {}
        self.vip_max_chars = self._safe_int(vip.get("vip_max_chars"), 0)
        self.vip_trim_target_ratio = self._safe_optional_ratio(
            vip.get("vip_trim_target_ratio")
        )
        self.vip_users = self._to_str_set(vip.get("vip_users", []))
        self.vip_groups = self._to_str_set(vip.get("vip_groups", []))
        # 白名单设置
        wl = config.get("whitelist_settings") or {}
        self.whitelist_users = self._to_str_set(wl.get("whitelist_users", []))
        self.whitelist_groups = self._to_str_set(wl.get("whitelist_groups", []))

        self._payload_hook_installed = False
        if self.trim_mode == "payload_only":
            self._payload_hook_installed = self._install_payload_hook()

    def _safe_int(self, value, default: int) -> int:
        """安全转换为整数"""
        try:
            return int(value) if value is not None else default
        except (ValueError, TypeError):
            return default

    def _safe_ratio(self, value, default: float) -> float:
        """安全转换为 (0.1 ~ 1.0) 范围内的浮点数比例"""
        try:
            ratio = float(value) if value is not None else default
        except (ValueError, TypeError):
            ratio = default
        return max(0.1, min(1.0, ratio))

    def _safe_optional_ratio(self, value) -> float:
        """安全转换为可选比例：<= 0 或无效返回 0.0（表示沿用基础设置），否则钳制到 (0.1 ~ 1.0)"""
        if value is None:
            return 0.0
        try:
            ratio = float(value)
        except (ValueError, TypeError):
            return 0.0
        if ratio <= 0:
            return 0.0
        return max(0.1, min(1.0, ratio))

    def _to_str_set(self, items) -> set:
        """将列表转换为字符串集合，兼容数字和字符串混合输入"""
        if not items:
            return set()
        if not isinstance(items, (list, tuple, set)):
            return {str(items)}
        return {str(item).strip() for item in items if item is not None}

    def _in_whitelist(self, id_value: str, whitelist: set) -> bool:
        """检查ID是否在白名单中，兼容类型"""
        if not id_value:
            return False
        return str(id_value).strip() in whitelist

    @filter.on_llm_request()
    async def trim_context(
        self,
        event: AstrMessageEvent,
        request: ProviderRequest,
        *args,
        **kwargs,
    ):
        """在LLM请求前确定裁剪档位；payload_only 模式仅裁剪发包副本不改正式库，in_place 模式原地裁剪"""
        try:
            _CURRENT_TRIM_PLAN.set(None)

            is_private = event.is_private_chat()

            # 检查生效范围
            if self.apply_to == "private" and not is_private:
                return
            if self.apply_to == "group" and is_private:
                return

            # 获取身份信息
            sender_id = event.get_sender_id()
            group_id = None if is_private else event.get_group_id()

            # 检查白名单用户
            if self._in_whitelist(sender_id, self.whitelist_users):
                return

            # 检查白名单群聊
            if group_id and self._in_whitelist(group_id, self.whitelist_groups):
                return

            # 确定该用户/群适用的档位上限与裁剪比例（优先级：VIP > 默认）
            effective_max, effective_ratio = self._resolve_tier(
                sender_id, group_id
            )

            # 无损发送层模式：不碰 request.contexts（保护正式库完整历史），交由发送层裁剪发包副本
            if self.trim_mode == "payload_only" and self._payload_hook_installed:
                sp_prefix = str(getattr(request, "system_prompt", "") or "").strip()[:64]
                _CURRENT_TRIM_PLAN.set((effective_max, effective_ratio, sp_prefix))
                return

            # 旧版原地模式（或发送层钩子未能挂载时的兜底）
            if not request.contexts or not isinstance(request.contexts, list):
                return

            trimmed, stats = self._trim_history_list(
                list(request.contexts), effective_max, effective_ratio
            )
            if stats["trimmed_count"] > 0:
                request.contexts[:] = trimmed
                logger.info(
                    f"[ChillChat] 触发上限({effective_max})，按比例({effective_ratio:.2f})裁剪了 "
                    f"{stats['trimmed_count']} 条历史记录，剩余 {len(trimmed)} 条，"
                    f"字符数: {stats['original_chars']} -> {stats['final_chars']} "
                    f"(目标 <= {stats['target_chars']})"
                )
        except Exception as e:
            logger.error(f"[ChillChat] 裁剪上下文时出错: {e}")

    def _split_into_rounds(self, messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """按完整用户轮次分组：每条非续轮的 user 消息开启新的一轮，开头的孤儿消息归为首组。"""
        rounds: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for msg in messages:
            starts_turn = (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and not msg.get("_turn_continuation", False)
            )
            if starts_turn and current:
                rounds.append(current)
                current = []
            current.append(msg)
        if current:
            rounds.append(current)
        return rounds

    def _truncate_tool_message(
        self, msg: dict[str, Any], limit: int
    ) -> dict[str, Any]:
        """对单条 tool 消息创建缩略副本，绝不原地修改原消息对象。"""
        limit = max(0, int(limit))
        orig_len = self._calc_message_chars(msg)
        if orig_len <= limit:
            return msg

        omitted = orig_len - limit
        suffix = f"...\n[ChillChat: 工具输出已节选，原长 {orig_len} 字，已省略 {omitted} 字]"
        # 防负优化：如果加上节选提示后反而比原文本更长，直接保留原文
        if limit + len(suffix) >= orig_len:
            return msg

        copied = dict(msg)
        content = msg.get("content", "")

        if isinstance(content, str):
            copied["content"] = content[:limit] + suffix
            return copied

        if isinstance(content, list):
            remaining = limit
            new_parts: list[Any] = []
            appended_suffix = False
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = str(item.get("text", ""))
                    if remaining <= 0:
                        if not appended_suffix:
                            new_item = dict(item)
                            new_item["text"] = suffix
                            new_parts.append(new_item)
                            appended_suffix = True
                        continue
                    if len(text) <= remaining:
                        new_parts.append(dict(item))
                        remaining -= len(text)
                    else:
                        new_item = dict(item)
                        new_item["text"] = text[:remaining] + suffix
                        new_parts.append(new_item)
                        remaining = 0
                        appended_suffix = True
                else:
                    new_parts.append(item)
            if not appended_suffix:
                new_parts.append({"type": "text", "text": suffix})
            copied["content"] = new_parts
            return copied

        return copied

    def _excerpt_history_tools(
        self, history: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """对历史轮次执行单轮工具总长度检查：单轮内 tool 总字符数超过阈值时自动节选副本。"""
        before_chars = self._calc_context_chars(history)
        if (
            not history
            or not self.enable_tool_excerpt
            or self.tool_excerpt_max_chars <= 0
        ):
            return history, {
                "rounds_excerpted": 0,
                "tools_excerpted": 0,
                "before_chars": before_chars,
                "after_chars": before_chars,
            }

        limit = self.tool_excerpt_max_chars
        rounds = self._split_into_rounds(history)
        result: list[dict[str, Any]] = []
        rounds_excerpted = 0
        tools_excerpted = 0

        for rnd in rounds:
            tool_entries: list[tuple[int, int]] = []
            for idx, msg in enumerate(rnd):
                if isinstance(msg, dict) and msg.get("role") == "tool":
                    tool_entries.append((idx, self._calc_message_chars(msg)))

            round_tool_chars = sum(length for _, length in tool_entries)
            if not tool_entries or round_tool_chars <= limit:
                result.extend(rnd)
                continue

            # 水填充分配单轮预算：短工具输出原样保留，把剩余配额平均分给超长的工具输出
            quotas: dict[int, int] = {}
            sorted_entries = sorted(tool_entries, key=lambda item: item[1])
            remaining_budget = limit
            remaining_count = len(sorted_entries)
            for idx, length in sorted_entries:
                fair_cap = max(1, remaining_budget // remaining_count)
                if length <= fair_cap:
                    quotas[idx] = length
                    remaining_budget = max(0, remaining_budget - length)
                    remaining_count -= 1
                else:
                    quotas[idx] = fair_cap
                    remaining_budget = max(0, remaining_budget - fair_cap)
                    remaining_count -= 1

            round_changed = False
            for idx, msg in enumerate(rnd):
                if idx in quotas and self._calc_message_chars(msg) > quotas[idx]:
                    truncated = self._truncate_tool_message(msg, quotas[idx])
                    result.append(truncated)
                    if truncated is not msg:
                        tools_excerpted += 1
                        round_changed = True
                else:
                    result.append(msg)

            if round_changed:
                rounds_excerpted += 1

        after_chars = self._calc_context_chars(result)
        return result, {
            "rounds_excerpted": rounds_excerpted,
            "tools_excerpted": tools_excerpted,
            "before_chars": before_chars,
            "after_chars": after_chars,
        }

    def _trim_history_list(
        self, history: list, effective_max: int, effective_ratio: float
    ) -> tuple[list, dict[str, int]]:
        """对历史消息列表副本执行按完整轮次的高水位裁剪 + 保底不归零，不修改调用方原列表。"""
        original_chars = self._calc_context_chars(history)
        if original_chars <= effective_max:
            return history, {
                "original_chars": original_chars,
                "final_chars": original_chars,
                "trimmed_count": 0,
                "target_chars": effective_max,
            }

        target_chars = max(1, int(effective_max * effective_ratio))
        original_count = len(history)
        rounds = self._split_into_rounds(history)

        # 跳过开头不以 user 起始的孤儿碎片
        while rounds and (
            not isinstance(rounds[0][0], dict)
            or rounds[0][0].get("role") != "user"
            or rounds[0][0].get("_turn_continuation", False)
        ):
            rounds.pop(0)

        if not rounds:
            return [], {
                "original_chars": original_chars,
                "final_chars": 0,
                "trimmed_count": original_count,
                "target_chars": target_chars,
            }

        round_chars = [self._calc_context_chars(rnd) for rnd in rounds]
        total_chars = sum(round_chars)

        # 按完整轮次从最旧开始丢弃，保底至少保留最近 1 轮历史，绝不裁空导致上下文断点
        drop_idx = 0
        while total_chars > target_chars and len(rounds) - drop_idx > 1:
            total_chars -= round_chars[drop_idx]
            drop_idx += 1

        kept_rounds = rounds[drop_idx:]
        working = [msg for rnd in kept_rounds for msg in rnd]
        fixed = self._fix_contexts(working)

        # 终极兜底：若最后一轮因异常工具结构被 _fix_contexts 滤空，则剥离工具保留 user + assistant 文本
        if not fixed and kept_rounds:
            fallback: list = []
            for msg in kept_rounds[-1]:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                if role == "user":
                    fallback.append(msg)
                elif role == "assistant" and not msg.get("tool_calls"):
                    fallback.append(msg)
            fixed = fallback

        final_chars = self._calc_context_chars(fixed)
        return fixed, {
            "original_chars": original_chars,
            "final_chars": final_chars,
            "trimmed_count": original_count - len(fixed),
            "target_chars": target_chars,
        }

    def trim_payload_messages(
        self,
        messages: list[dict[str, Any]],
        effective_max: int,
        effective_ratio: float,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """无损处理发送层 payloads['messages']：保留 system 与当前轮，对历史轮次先做单轮工具节选再按轮裁剪。"""
        empty_stats = {
            "original_chars": 0,
            "final_chars": 0,
            "trimmed_count": 0,
            "target_chars": effective_max,
            "rounds_excerpted": 0,
            "tools_excerpted": 0,
            "excerpt_before_chars": 0,
            "excerpt_after_chars": 0,
        }
        if not isinstance(messages, list) or len(messages) <= 1:
            return messages, empty_stats

        # 分离头部 system 消息
        sys_end = 0
        while (
            sys_end < len(messages)
            and isinstance(messages[sys_end], dict)
            and messages[sys_end].get("role") == "system"
        ):
            sys_end += 1

        system_msgs = messages[:sys_end]
        rest = messages[sys_end:]

        # 找到最后一条非续轮 user 消息：其之前为历史上下文，其及之后为当前轮（含当前轮工具循环）
        last_user_idx = -1
        for i in range(len(rest) - 1, -1, -1):
            if (
                isinstance(rest[i], dict)
                and rest[i].get("role") == "user"
                and not rest[i].get("_turn_continuation", False)
            ):
                last_user_idx = i
                break
        if last_user_idx == -1:
            for i in range(len(rest) - 1, -1, -1):
                if isinstance(rest[i], dict) and rest[i].get("role") == "user":
                    last_user_idx = i
                    break

        if last_user_idx <= 0:
            return messages, empty_stats

        history = rest[:last_user_idx]
        current_turn = rest[last_user_idx:]

        # 第一步：对已结束的历史轮次执行单轮工具长度检查与节选（不碰当前轮、不碰原始对象）
        excerpted_history, excerpt_stats = self._excerpt_history_tools(history)

        # 第二步：按完整轮次执行高水位裁剪（保底不归零）
        trimmed_history, trim_stats = self._trim_history_list(
            excerpted_history, effective_max, effective_ratio
        )

        stats = {
            **trim_stats,
            "rounds_excerpted": excerpt_stats["rounds_excerpted"],
            "tools_excerpted": excerpt_stats["tools_excerpted"],
            "excerpt_before_chars": excerpt_stats["before_chars"],
            "excerpt_after_chars": excerpt_stats["after_chars"],
        }
        if stats["tools_excerpted"] <= 0 and stats["trimmed_count"] <= 0:
            return messages, stats

        return system_msgs + trimmed_history + current_turn, stats

    def _on_payload(self, provider_self: Any, payloads: dict[str, Any]) -> None:
        plan = _CURRENT_TRIM_PLAN.get()
        if plan is None or not isinstance(payloads, dict):
            return
        messages = payloads.get("messages")
        if not isinstance(messages, list) or not messages:
            return

        effective_max, effective_ratio, expected_sp_prefix = plan

        # 宽松防误伤校验：如果主对话记录了 system_prompt 前缀，但本次请求没有匹配的 system 消息
        # （说明是同一协程内某个工具/后台总结自行发起的 provider.text_chat），直接放行不裁
        if expected_sp_prefix:
            first_msg = messages[0] if isinstance(messages[0], dict) else {}
            if first_msg.get("role") != "system":
                return
            actual_sp = str(first_msg.get("content", "") or "").strip()
            if not actual_sp.startswith(expected_sp_prefix):
                return

        new_messages, stats = self.trim_payload_messages(
            messages, effective_max, effective_ratio
        )
        if stats["tools_excerpted"] > 0 or stats["trimmed_count"] > 0:
            # 同步切片更新临时 context_query，确保图片报错重试时也使用处理结果（绝不碰数据库）
            messages[:] = new_messages
            payloads["messages"] = messages
            if stats["tools_excerpted"] > 0:
                logger.debug(
                    f"[ChillChat] (无损发送层) 历史工具节选：压缩了 {stats['rounds_excerpted']} 轮共 "
                    f"{stats['tools_excerpted']} 条工具输出（正式库未改动），"
                    f"字符数: {stats['excerpt_before_chars']} -> {stats['excerpt_after_chars']} "
                    f"(单轮工具上限 {self.tool_excerpt_max_chars})"
                )
            if stats["trimmed_count"] > 0:
                logger.debug(
                    f"[ChillChat] (无损发送层) 触发上限({effective_max})，按比例({effective_ratio:.2f})裁剪了 "
                    f"{stats['trimmed_count']} 条发包历史（正式库未改动），"
                    f"字符数: {stats['original_chars']} -> {stats['final_chars']} "
                    f"(目标 <= {stats['target_chars']})"
                )

    def _install_payload_hook(self) -> bool:
        try:
            from astrbot.core.provider.sources.openai_source import (
                ProviderOpenAIOfficial,
            )
        except Exception as exc:
            logger.warning(
                f"[ChillChat] 未能导入 ProviderOpenAIOfficial，回退为原地裁剪模式: {exc}"
            )
            return False

        if not hasattr(ProviderOpenAIOfficial, "_finally_convert_payload"):
            logger.warning(
                "[ChillChat] ProviderOpenAIOfficial 缺少 _finally_convert_payload，回退为原地裁剪模式"
            )
            return False

        pipeline = getattr(ProviderOpenAIOfficial, _PIPELINE_ATTR, None)
        if pipeline is None:
            orig_fn = ProviderOpenAIOfficial._finally_convert_payload
            pipeline = []
            setattr(ProviderOpenAIOfficial, _ORIG_FN_ATTR, orig_fn)
            setattr(ProviderOpenAIOfficial, _PIPELINE_ATTR, pipeline)

            def _dispatched_finally_convert_payload(
                provider_self: Any, payloads: dict[str, Any]
            ) -> None:
                orig_fn(provider_self, payloads)
                hooks = list(getattr(ProviderOpenAIOfficial, _PIPELINE_ATTR, None) or [])
                for _, key, fn in hooks:
                    try:
                        fn(provider_self, payloads)
                    except Exception as exc:
                        logger.warning(
                            f"[PayloadPipeline] 钩子 {key} 执行异常，已放行原请求: {exc}"
                        )

            setattr(ProviderOpenAIOfficial, _DISPATCHER_ATTR, _dispatched_finally_convert_payload)
            ProviderOpenAIOfficial._finally_convert_payload = (  # type: ignore[method-assign]
                _dispatched_finally_convert_payload
            )

        pipeline[:] = [item for item in pipeline if item[1] != _CHILLCHAT_HOOK_KEY]
        pipeline.append(
            (_CHILLCHAT_HOOK_PRIORITY, _CHILLCHAT_HOOK_KEY, self._on_payload)
        )
        pipeline.sort(key=lambda item: (item[0], item[1]))
        logger.info("[ChillChat] 已挂载无损发送层裁剪钩子（priority=20，不修改正式库）")
        return True

    def _uninstall_payload_hook(self) -> None:
        try:
            from astrbot.core.provider.sources.openai_source import (
                ProviderOpenAIOfficial,
            )
        except Exception:
            return

        pipeline = getattr(ProviderOpenAIOfficial, _PIPELINE_ATTR, None)
        if not isinstance(pipeline, list):
            return

        pipeline[:] = [item for item in pipeline if item[1] != _CHILLCHAT_HOOK_KEY]
        if not pipeline:
            orig_fn = getattr(ProviderOpenAIOfficial, _ORIG_FN_ATTR, None)
            dispatcher = getattr(ProviderOpenAIOfficial, _DISPATCHER_ATTR, None)
            if (
                orig_fn is not None
                and ProviderOpenAIOfficial._finally_convert_payload is dispatcher
            ):
                ProviderOpenAIOfficial._finally_convert_payload = orig_fn  # type: ignore[method-assign]
                try:
                    delattr(ProviderOpenAIOfficial, _PIPELINE_ATTR)
                    delattr(ProviderOpenAIOfficial, _ORIG_FN_ATTR)
                    delattr(ProviderOpenAIOfficial, _DISPATCHER_ATTR)
                except Exception:
                    pass

    async def terminate(self) -> None:
        self._uninstall_payload_hook()

    def _resolve_tier(
        self, sender_id: str, group_id: str | None
    ) -> tuple[int, float]:
        """根据用户/群确定适用的上下文上限和裁剪保留比例，优先级：VIP > 默认"""
        if self.vip_max_chars > 0:
            is_vip = self._in_whitelist(sender_id, self.vip_users) or (
                bool(group_id) and self._in_whitelist(group_id, self.vip_groups)
            )
            if is_vip:
                vip_ratio = (
                    self.vip_trim_target_ratio
                    if self.vip_trim_target_ratio > 0
                    else self.trim_target_ratio
                )
                return self.vip_max_chars, vip_ratio
        return self.max_chars, self.trim_target_ratio

    def _calc_message_chars(self, ctx: Any) -> int:
        """计算单条消息的字符数"""
        if not isinstance(ctx, dict):
            return 0
        content = ctx.get("content", "")
        if isinstance(content, str):
            return len(content)
        if isinstance(content, list):
            total = 0
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    total += len(str(item.get("text", "")))
            return total
        return 0

    def _calc_context_chars(self, contexts: list) -> int:
        """计算上下文列表的总字符数"""
        if not contexts:
            return 0
        return sum(self._calc_message_chars(ctx) for ctx in contexts)

    def _fix_contexts(self, contexts: list) -> list:
        """修复裁剪后的上下文列表，确保符合 LLM API 要求。

        1. 确保首条消息是 user 角色（跳过开头的孤儿 tool / 落单 assistant）
        2. 确保 assistant(tool_calls) 与 tool 响应配对完整，丢弃不完整的配对
        """
        if not contexts:
            return contexts

        # --- 第一步：跳过开头所有非 user 的消息 ---
        start = 0
        for i, msg in enumerate(contexts):
            if isinstance(msg, dict) and msg.get("role") == "user":
                start = i
                break
        else:
            # 整个列表里没有 user 消息，返回空列表
            return []

        trimmed = contexts[start:]

        # --- 第二步：确保 tool 配对完整 ---
        fixed: list = []
        pending_assistant: dict | None = None
        pending_tools: list = []

        def flush():
            nonlocal pending_assistant, pending_tools
            if pending_assistant is not None and pending_tools:
                fixed.append(pending_assistant)
                fixed.extend(pending_tools)
            pending_assistant = None
            pending_tools = []

        for msg in trimmed:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")

            if role == "tool":
                if pending_assistant is not None:
                    pending_tools.append(msg)
                # 没有 pending_assistant 的孤儿 tool 直接丢弃
                continue

            if role == "assistant" and msg.get("tool_calls"):
                flush()
                pending_assistant = msg
                continue

            # 普通消息（user / 无 tool_calls 的 assistant）
            flush()
            fixed.append(msg)

        flush()
        return fixed
