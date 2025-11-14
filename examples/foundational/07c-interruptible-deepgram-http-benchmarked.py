#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#
# MODIFIED: Added TTS timing instrumentation for benchmarking

import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    LLMRunFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramHttpTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

load_dotenv(override=True)


class TTSTimingObserver(FrameProcessor):
    """
    Observer that measures TTS timing with 6 granular milestones:
    1. Service init (one-time, measured at bot startup)
    2. Time until request (TTSStartedFrame)
    3. Time until response (first frame after TTS started)
    4. TTFB (first audio frame)
    5. TTLB (last audio frame)
    6. Time until results (TTSStoppedFrame)
    """

    def __init__(self, output_dir: str = "/Users/johnvajda/Documents/Github/sdk-testing/Python/python-sdk-pipecat-troubleshooting/results/pipecat/pipecat_reproduction"):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.metrics: List[Dict[str, Any]] = []

        # Current TTS request state
        self._current_request_start: Optional[float] = None
        self._current_timing: Dict[str, float] = {}
        self._current_bytes = 0
        self._current_frame_count = 0
        self._ttfb: Optional[float] = None
        self._first_audio_seen = False
        self._real_network_ttfb_tts: Optional[float] = None
        self._real_network_ttfb_llm: Optional[float] = None

        # State tracking for proper metric attribution
        # (TTS MetricsFrame arrives BEFORE TTSStartedFrame)
        self._expecting_tts_metrics = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and capture TTS timing."""
        await super().process_frame(frame, direction)

        # Debug: Log all frame types
        if isinstance(frame, (TTSStartedFrame, TTSStoppedFrame, MetricsFrame)):
            logger.info(f"Observer received frame: {type(frame).__name__} (direction: {direction})")

        # Capture real network TTFB from PipeCat's built-in metrics
        if isinstance(frame, MetricsFrame):
            logger.info(f"MetricsFrame received! Data types: {[type(d).__name__ for d in frame.data]}")
            for data in frame.data:
                if isinstance(data, TTFBMetricsData):
                    ttfb_value = data.value * 1000.0  # Convert to ms

                    # State machine: TTS MetricsFrame arrives BEFORE TTSStartedFrame
                    if self._expecting_tts_metrics:
                        # This is TTS TTFB (arrives right before TTSStartedFrame)
                        self._real_network_ttfb_tts = ttfb_value
                        logger.info(f"TTS Real Network TTFB: {self._real_network_ttfb_tts:.1f}ms")
                        self._expecting_tts_metrics = False
                    else:
                        # This is LLM TTFB
                        self._real_network_ttfb_llm = ttfb_value
                        logger.info(f"LLM Real Network TTFB: {self._real_network_ttfb_llm:.1f}ms")
                        # After LLM, we expect TTS metrics next
                        self._expecting_tts_metrics = True

        if isinstance(frame, TTSStartedFrame):
            # Milestone 1: Start of TTS request
            self._current_request_start = time.perf_counter()
            self._current_timing = {}
            self._current_bytes = 0
            self._current_frame_count = 0
            self._ttfb = None
            self._first_audio_seen = False
            # DON'T reset self._real_network_ttfb_tts - we just captured it before this frame!
            # Keep both LLM and TTS TTFB from the metrics that just arrived

            # Milestone 2: Time until request (immediate with Started frame)
            self._current_timing["time_until_request_ms"] = 0.0

            logger.info(f"TTS request started (LLM TTFB: {self._real_network_ttfb_llm:.1f}ms, TTS TTFB: {self._real_network_ttfb_tts:.1f}ms)" if self._real_network_ttfb_llm and self._real_network_ttfb_tts else "TTS request started")

        elif isinstance(frame, TTSAudioRawFrame) and self._current_request_start:
            self._current_frame_count += 1
            self._current_bytes += len(frame.audio)

            # Milestone 3: Time until response (first frame after started)
            if not self._first_audio_seen:
                elapsed = (time.perf_counter() - self._current_request_start) * 1000.0
                self._current_timing["time_until_response_ms"] = elapsed
                self._first_audio_seen = True

            # Milestone 4: TTFB (first audio frame)
            if self._ttfb is None:
                self._ttfb = (time.perf_counter() - self._current_request_start) * 1000.0

        elif isinstance(frame, TTSStoppedFrame) and self._current_request_start:
            # Milestone 5: TTLB (last audio frame - captured when stopped)
            ttlb = (time.perf_counter() - self._current_request_start) * 1000.0

            # Milestone 6: Time until results (same as TTLB for streaming)
            self._current_timing["time_until_results_ms"] = ttlb

            # Record metrics
            metric = {
                "ttfb_ms": self._ttfb if self._ttfb else ttlb,
                "ttlb_ms": ttlb,
                "bytes": float(self._current_bytes),
                "frame_count": self._current_frame_count,
                "timing_breakdown": self._current_timing,
                "real_network_ttfb_llm_ms": self._real_network_ttfb_llm,  # LLM TTFB
                "real_network_ttfb_tts_ms": self._real_network_ttfb_tts,  # TTS TTFB
            }

            self.metrics.append(metric)

            logger.info(
                f"TTS complete: Frame TTFB {metric['ttfb_ms']:.1f}ms, "
                f"LLM TTFB {metric['real_network_ttfb_llm_ms']:.1f}ms, "
                f"TTS TTFB {metric['real_network_ttfb_tts_ms'] if metric['real_network_ttfb_tts_ms'] else 'N/A'}, "
                f"TTLB {metric['ttlb_ms']:.1f}ms, "
                f"bytes {metric['bytes']:.0f}"
            )

            # Reset for next request
            self._current_request_start = None

        # Pass frame through
        await self.push_frame(frame, direction)

    def write_results(self, service_init_ms: float):
        """Write metrics to JSON and summary files."""
        if not self.metrics:
            logger.warning("No TTS metrics collected")
            return

        # Prevent duplicate saves
        if hasattr(self, '_results_written'):
            return
        self._results_written = True

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = self.output_dir / "pipecat_http_live" / timestamp
        output_path.mkdir(parents=True, exist_ok=True)

        # Calculate summaries
        def _calc_stats(values: List[float]) -> Dict[str, float]:
            return {
                "min": min(values),
                "max": max(values),
                "avg": statistics.mean(values),
                "median": statistics.median(values),
            }

        ttfb_stats = _calc_stats([m["ttfb_ms"] for m in self.metrics])
        ttlb_stats = _calc_stats([m["ttlb_ms"] for m in self.metrics])
        bytes_stats = _calc_stats([m["bytes"] for m in self.metrics])

        # Real network TTFB stats (from PipeCat's MetricsFrame)
        real_ttfb_llm_values = [m["real_network_ttfb_llm_ms"] for m in self.metrics if m.get("real_network_ttfb_llm_ms") is not None]
        real_ttfb_llm_stats = _calc_stats(real_ttfb_llm_values) if real_ttfb_llm_values else None

        real_ttfb_tts_values = [m["real_network_ttfb_tts_ms"] for m in self.metrics if m.get("real_network_ttfb_tts_ms") is not None]
        real_ttfb_tts_stats = _calc_stats(real_ttfb_tts_values) if real_ttfb_tts_values else None

        timing_keys = ["time_until_request_ms", "time_until_response_ms", "time_until_results_ms"]
        timing_stats = {}
        for key in timing_keys:
            values = [m["timing_breakdown"][key] for m in self.metrics if key in m["timing_breakdown"]]
            if values:
                timing_stats[key] = _calc_stats(values)

        # Write metrics.json
        payload = {
            "benchmark": "pipecat_http_live",
            "generated_at": timestamp,
            "iterations": len(self.metrics),
            "service_init_ms": service_init_ms,
            "sdk_version": "http_direct",
            "runs": self.metrics,
            "summary": {
                "ttfb": ttfb_stats,
                "ttlb": ttlb_stats,
                "bytes": bytes_stats,
                "real_network_ttfb_llm": real_ttfb_llm_stats,  # Real LLM TTFB
                "real_network_ttfb_tts": real_ttfb_tts_stats,  # Real TTS TTFB
            },
            "timing_breakdown_summary": timing_stats,
        }

        with (output_path / "metrics.json").open("w") as f:
            json.dump(payload, f, indent=2)

        # Write summary.txt
        with (output_path / "summary.txt").open("w") as f:
            f.write("PipeCat Live + Deepgram HTTP TTS Benchmark\n")
            f.write(f"SDK Version: HTTP Direct\n")
            f.write(f"Iterations: {len(self.metrics)}\n")
            f.write(f"Service initialization (one-time): {service_init_ms:.1f} ms\n\n")

            # Individual runs
            for idx, m in enumerate(self.metrics, 1):
                f.write(
                    f"[{idx:02d}] TTFB {m['ttfb_ms']:.1f} ms  "
                    f"TTLB {m['ttlb_ms']:.1f} ms  bytes {int(m['bytes'])}  "
                    f"frames {m['frame_count']}\n"
                )

            # Timing breakdown (chronological order of events)
            f.write(f"\nPer-Request Timing Breakdown (chronological):\n")

            # 1. LLM generates response (happens first)
            if real_ttfb_llm_stats:
                f.write(
                    f"  [1] LLM Network TTFB: "
                    f"avg {real_ttfb_llm_stats['avg']:.1f} ms  median {real_ttfb_llm_stats['median']:.1f} ms  "
                    f"min {real_ttfb_llm_stats['min']:.1f}  max {real_ttfb_llm_stats['max']:.1f}\n"
                )

            # 2. TTS makes HTTP request and receives first byte
            if real_ttfb_tts_stats:
                f.write(
                    f"  [2] TTS Network TTFB: "
                    f"avg {real_ttfb_tts_stats['avg']:.1f} ms  median {real_ttfb_tts_stats['median']:.1f} ms  "
                    f"min {real_ttfb_tts_stats['min']:.1f}  max {real_ttfb_tts_stats['max']:.1f}\n"
                )

            # 3. Frame-level timing (observer perspective, starts at TTSStartedFrame)
            for key, label in [
                ("time_until_request_ms", "[3] Frame Processing Start"),
                ("time_until_response_ms", "[4] Frame First Audio"),
            ]:
                if key in timing_stats:
                    s = timing_stats[key]
                    f.write(
                        f"  {label}: "
                        f"avg {s['avg']:.1f} ms  median {s['median']:.1f} ms  "
                        f"min {s['min']:.1f}  max {s['max']:.1f}\n"
                    )

            # 5. Total time to receive all audio
            f.write(
                f"  [5] TTLB (All Audio): "
                f"avg {ttlb_stats['avg']:.1f} ms  median {ttlb_stats['median']:.1f} ms  "
                f"min {ttlb_stats['min']:.1f}  max {ttlb_stats['max']:.1f}\n"
            )

            if "time_until_results_ms" in timing_stats:
                s = timing_stats["time_until_results_ms"]
                f.write(
                    f"  Time Until Results: "
                    f"avg {s['avg']:.1f} ms  median {s['median']:.1f} ms  "
                    f"min {s['min']:.1f}  max {s['max']:.1f}\n"
                )

        logger.info(f"Results written to {output_path}")


# Store timing observer globally so we can write results on shutdown
timing_observer: Optional[TTSTimingObserver] = None
service_init_time_ms: float = 0.0


transport_params = {
    "daily": lambda: DailyParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
        turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams()),
    ),
    "twilio": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
        turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams()),
    ),
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
        turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams()),
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    global timing_observer, service_init_time_ms

    logger.info(f"Starting bot with TTS timing instrumentation (HTTP)")

    async with aiohttp.ClientSession() as session:
        # Measure service initialization
        init_start = time.perf_counter()

        stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))
        tts = DeepgramHttpTTSService(
            api_key=os.getenv("DEEPGRAM_API_KEY"),
            voice="aura-2-andromeda-en",
            aiohttp_session=session,
        )
        llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"))

        # Create timing observer
        timing_observer = TTSTimingObserver()

        service_init_time_ms = (time.perf_counter() - init_start) * 1000.0
        logger.info(f"Service initialization: {service_init_time_ms:.1f} ms")

        messages = [
            {
                "role": "system",
                "content": "You are a helpful LLM in a WebRTC call. Your goal is to demonstrate your capabilities in a succinct way. Your output will be converted to audio so don't include special characters in your answers. Respond to what the user said in a creative and helpful way.",
            },
        ]

        context = LLMContext(messages)
        context_aggregator = LLMContextAggregatorPair(context)

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                context_aggregator.user(),
                llm,
                tts,
                timing_observer,  # Insert timing observer after TTS
                transport.output(),
                context_aggregator.assistant(),
            ]
        )

        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
            idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        )

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info(f"Client connected")
            messages.append({"role": "system", "content": "Please introduce yourself to the user."})
            await task.queue_frames([LLMRunFrame()])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info(f"Client disconnected - writing metrics...")

            # Write metrics before canceling
            if timing_observer:
                timing_observer.write_results(service_init_time_ms)

            await task.cancel()

        runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)

        try:
            await runner.run(task)
        finally:
            # Write metrics on shutdown if not already written
            if timing_observer and timing_observer.metrics:
                timing_observer.write_results(service_init_time_ms)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()

