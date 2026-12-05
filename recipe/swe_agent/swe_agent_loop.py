"""SweAgentLoop：在标准 ToolAgentLoop 基础上向工具注入任务元信息。

verl 0.10.0 的 ToolAgentLoop 不会把数据行的 extra_info 传给工具，
SWE 工具（docker 容器按任务镜像启动）需要知道 instance_id/image 等元信息，
故注册自定义 agent loop（数据行 agent_name="swe_agent" 路由至此）：

- 进入状态机前：把 extra_info 里的任务元信息写入 agent_data.extra_fields["task"]
- 轨迹结束后：调用工具的 cleanup_trajectory 销毁该轨迹的 Docker 容器
"""
from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop

from recipe.swe_agent import swe_tools


@register("swe_agent")
class SweAgentLoop(ToolAgentLoop):
    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        # ---- 与 ToolAgentLoop.run 相同的初始化（含任务注入）----
        messages = list(kwargs["raw_prompt"])
        multi_modal_data = await self.process_multi_modal_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")
        mm_processor_kwargs = self._get_mm_processor_kwargs(audios)

        metrics = {}
        request_id = self._make_request_id(priority, self.rollout_config.full_determinism)
        tools_kwargs = kwargs.get("tools_kwargs", {})

        agent_data = AgentData(
            messages=messages,
            image_data=images,
            video_data=videos,
            audio_data=audios,
            mm_processor_kwargs=mm_processor_kwargs,
            metrics=metrics,
            request_id=request_id,
            tools_kwargs=tools_kwargs,
        )

        # 注入任务元信息：SWE 工具据此启动对应镜像的容器
        extra_info = kwargs.get("extra_info", {}) or {}
        agent_data.extra_fields["task"] = {
            "instance_id": extra_info.get("instance_id"),
            "repo": extra_info.get("repo"),
            "image": extra_info.get("image"),
            "base_commit": extra_info.get("base_commit"),
        }

        # Per-sample tool selection (与基类一致)
        tool_selection = extra_info.get("tool_selection")
        if tool_selection and self.tools:
            selected = {name: self.tools[name] for name in tool_selection if name in self.tools}
            agent_data._active_tools = selected
            agent_data._active_tool_schemas = [
                t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in selected.values()
            ]
        else:
            agent_data._active_tools = self.tools
            agent_data._active_tool_schemas = self.tool_schemas

        # ---- 状态机（与基类一致）----
        try:
            state = AgentState.PENDING
            while state != AgentState.TERMINATED:
                if state == AgentState.PENDING:
                    state = await self._handle_pending_state(agent_data, sampling_params)
                elif state == AgentState.GENERATING:
                    state = await self._handle_generating_state(agent_data, sampling_params)
                elif state == AgentState.PROCESSING_TOOLS:
                    state = await self._handle_processing_tools_state(agent_data)
                else:
                    state = AgentState.TERMINATED
        finally:
            # 轨迹结束（含异常）：销毁该轨迹的 Docker 容器
            try:
                await swe_tools.cleanup_trajectory(agent_data)
            except Exception:
                pass

        # ---- 输出组装（与基类一致）----
        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask):]
        prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - len(agent_data.response_mask)]
        multi_modal_data = {}
        if agent_data.image_data is not None:
            multi_modal_data["images"] = agent_data.image_data
        if agent_data.video_data is not None:
            multi_modal_data["videos"] = agent_data.video_data
        if agent_data.audio_data is not None:
            multi_modal_data["audios"] = agent_data.audio_data

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=agent_data.response_mask[: self.response_length],
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=agent_data.mm_processor_kwargs,
            mm_processor_output=agent_data.mm_processor_output,
            response_logprobs=agent_data.response_logprobs[: self.response_length]
            if agent_data.response_logprobs
            else None,
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=agent_data.metrics,
            routed_experts=(
                agent_data.routed_experts[: len(prompt_ids) + self.response_length]
                if agent_data.routed_experts
                else None
            ),
            extra_fields=agent_data.extra_fields,
        )
        output.extra_fields.update({"turn_scores": agent_data.turn_scores, "tool_rewards": agent_data.tool_rewards})
        return output
