"""Structural conformance checks.

These pass against the bones and must keep passing as bodies land: they encode
the signatures in docs/architecture/MODULES.md, the contract-per-module rule, and the two
standing rules about imports and randomness. They are the tests that catch
drift, so keep them strict.
"""

import ast
import importlib
import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"

MODULES = (
    "core/state.py",
    "core/drives.py",
    "core/rng.py",
    "core/tick.py",
    "core/clock.py",
    "memory/episodic.py",
    "memory/semantic.py",
    "memory/consolidate.py",
    "memory/index.py",
    "memory/sqlite_store.py",
    "memory/stores.py",
    "memory/dynamics.py",
    "memory/integrity.py",
    "memory/cortex.py",
    "envs/base.py",
    "envs/causal_lab.py",
    "envs/catalyst_lab.py",
    "envs/scienceworld_env.py",
    "envs/code_arena.py",
    "envs/social_arena.py",
    "epistemic/hypotheses.py",
    "epistemic/abstraction.py",
    "epistemic/causal.py",
    "epistemic/counterfactual.py",
    "epistemic/text_grounding.py",
    "epistemic/beliefs_v2.py",
    "epistemic/planner.py",
    "epistemic/unified_world.py",
    "epistemic/unified_planner.py",
    "epistemic/constitution.py",
    "epistemic/organism.py",
    "epistemic/self_improve.py",
    "cognition/goals.py",
    "cognition/plan.py",
    "cognition/verify.py",
    "cognition/evaluator_catalog.py",
    "cognition/critic.py",
    "cognition/world_model.py",
    "cognition/tasks.py",
    "environments/scienceworld.py",
    "environments/benchmark.py",
    "environments/scienceworld_pilot.py",
    "senses/fs.py",
    "senses/web.py",
    "senses/papers.py",
    "senses/user.py",
    "hands/exec.py",
    "hands/sandbox.py",
    "hands/checkpoint.py",
    "hands/rollback.py",
    "body/watchdog.py",
    "body/budget.py",
    "body/health.py",
    "body/lifecycle.py",
    "self/model.py",
    "self/narrative.py",
    "self/journal.py",
    "self/docs.py",
    "self/capabilities.py",
    "research/extract.py",
    "research/beliefs.py",
    "research/explore.py",
    "research/social.py",
    "self/improvement.py",
    "comms/report.py",
    "runtime/versioning.py",
    "runtime/actions.py",
    "runtime/events.py",
    "runtime/telemetry.py",
    "runtime/scheduler.py",
    "runtime/plugins.py",
    "runtime/transactions.py",
    "runtime/isolation.py",
    "runtime/repro.py",
    "runtime/diagnostics.py",
    "runtime/bench.py",
    "runtime/kernel.py",
    "embodiment/filesystem.py",
    "embodiment/terminal.py",
    "embodiment/network.py",
    "embodiment/browser.py",
    "embodiment/desktop.py",
    "embodiment/sensors.py",
    "embodiment/robotics.py",
    "embodiment/world.py",
    "embodiment/tools.py",
    "embodiment/bench.py",
    "perception/modalities.py",
    "perception/temporal_tracking.py",
    "perception/scene.py",
    "perception/cortex.py",
    "representation/spaces.py",
    "representation/graphs.py",
    "representation/schemas.py",
    "representation/cortex.py",
    "learning/parametric.py",
    "learning/interactive.py",
    "learning/continual.py",
    "learning/cortex.py",
    "reasoning/abduction_analogy.py",
    "reasoning/formal_hybrid.py",
    "reasoning/cortex.py",
    "unified_organism.py",
    "continuous_organism.py",
    "config.py",
    "storage.py",
    "main.py",
)

# Module-level callables and class constructors: parameter names, in order.
SIGNATURES = {
    "core/state.py": {"State": ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")},
    "core/drives.py": {
        "decay": ("vec", "dt"),
        "satisfy": ("vec", "drive", "amount"),
        "affect": ("vec",),
        "revise": ("weights", "outcomes"),
        "resolve_conflict": ("vec", "weights"),
        "demote_stalled": ("goals", "n"),
    },
    "core/rng.py": {"Rng": ("seed",)},
    "core/tick.py": {"run_tick": ("state", "action_executor")},
    "core/clock.py": {"now": (), "elapsed": ("since",)},
    "memory/episodic.py": {"append": ("entry",), "tail": ("n",), "range": ("t0", "t1")},
    "memory/semantic.py": {"write": ("fact", "source"), "get": ("fact_id",), "query": ("terms", "k"), "contains": ("statement",), "prune": ("threshold",), "fingerprint": ()},
    "memory/consolidate.py": {"sleep_pass": ("episodic", "semantic")},
    "memory/index.py": {"build": ("entries",), "lookup": ("terms",)},
    "memory/sqlite_store.py": {
        "default_db_path": (),
        "open_store": ("db_path",),
        "CognitiveStore": ("db_path",),
    },
    "memory/stores.py": {
        "SensoryItem": ("item_id", "modality", "payload", "salience", "created_tick", "expires_tick", "vsa_vector"),
        "SensoryMemory": ("capacity", "modality_tau"),
        "WorkingSlot": ("slot_id", "chunk_key", "content", "activation", "goal_relevance", "bound_ids", "last_refresh_tick", "vsa_vector"),
        "WorkingMemory": ("capacity", "refresh_decay"),
        "ProceduralEntry": ("skill_id", "name", "preconditions", "steps", "effects", "alpha", "beta", "executions", "successes", "steps_ema", "automaticity", "streak", "last_tick", "sha256"),
        "ProceduralMemory": ("auto_k",),
        "AutobiographicalEntry": ("entry_id", "tick", "epoch", "kind", "summary", "themes", "causal_refs", "milestone", "importance", "prev_hash", "sha256"),
        "AutobiographicalMemory": ("recent_limit",),
    },
    "memory/dynamics.py": {
        "tokenize_stemmed": ("text",),
        "base_level_activation": ("access_ticks", "current_tick", "decay"),
        "ebbinghaus_retention": ("elapsed_ticks", "stability", "decay"),
        "TemporalIndex": ("stability_gain",),
        "AssociativeHopfield": ("dim", "beta", "max_patterns"),
        "SpreadingGraph": (),
        "HybridRetriever": ("k1", "b"),
        "PrioritizedReplayBuffer": ("capacity", "alpha"),
        "ConsolidationEngine": ("min_support",),
        "ForgettingPolicy": ("decay", "interference_weight", "floor"),
        "ReconsolidationEngine": ("lability_window", "unlock_pe_threshold"),
    },
    "memory/integrity.py": {
        "payload_digest": ("record",),
        "FalseMemoryDetector": ("lure_threshold", "low_source_threshold"),
        "MemoryConfidenceModel": ("prior_alpha", "prior_beta"),
        "MemoryRepairEngine": (),
        "IdentityConsistencyEngine": (),
    },
    "memory/cortex.py": {
        "MemoryCortex": ("working_capacity", "vsa_dim", "seed", "replay_alpha", "decay_rate", "lability_window"),
    },
    "envs/base.py": {
        "Observation": ("env_id", "variation", "step", "text", "entities", "predicates", "legal_actions", "metadata"),
        "StepResult": ("observation", "reward", "external_score", "terminated", "truncated", "info"),
        "ConsequentialEnv": (),
    },
    "envs/causal_lab.py": {"CausalLabEnv": ("step_limit",)},
    "envs/catalyst_lab.py": {"CatalystLabEnv": ("step_limit",)},
    "envs/scienceworld_env.py": {
        "parse_scienceworld_observation": ("task_description", "observation_text", "valid_actions"),
        "ScienceWorldConsequentialEnv": ("task_name", "step_limit"),
    },
    "envs/code_arena.py": {"CodeArenaEnv": ("step_limit",)},
    "envs/social_arena.py": {"SocialArenaEnv": ("step_limit", "mode")},
    "epistemic/hypotheses.py": {
        "extract_action_schema": ("action",),
        "extract_factored_features": ("observation", "target_entity"),
        "HypothesisEngine": ("alpha_prior", "min_eff_support", "max_abstention_entropy"),
    },
    "epistemic/abstraction.py": {
        "evaluate_prequential_mdl": ("transitions", "feature_subset", "kappa", "alpha_prior"),
        "MDLAbstractor": ("kappa", "alpha_prior", "min_samples"),
        "TrajectoryKernelModel": ("bandwidth", "alpha_prior"),
        "SkillInducer": ("min_support",),
    },
    "epistemic/causal.py": {"CausalModel": ("min_interventions", "alpha")},
    "epistemic/counterfactual.py": {"CounterfactualEngine": ()},
    "epistemic/text_grounding.py": {
        "parse_relational_action": ("action",),
        "lift_action_roles": ("observation", "action"),
        "parse_connect_ports": ("action",),
        "classify_port_components": ("observation",),
        "ContrastiveTextGrounder": (),
        "PragmaticDialogueGrounder": ("max_history",),
    },
    "epistemic/beliefs_v2.py": {
        "BayesianBeliefEngine": ("prior_prob", "trust_alpha", "trust_beta"),
        "AdaptiveTrustEngine": ("prior_prob", "trust_alpha", "trust_beta", "gamma", "surprise_threshold", "reset_streak"),
        "BOCPDTrustEngine": ("prior_prob", "trust_alpha", "trust_beta", "hazard", "max_run_length"),
        "RegimeSwitchingTrustEngine": ("prior_prob", "switch_prior", "drift_gamma"),
        "HybridTrustEngine": ("prior_prob", "hmm_switch_prior", "bocpd_hazard", "model_stickiness"),
        "MinimaxTrustEngine": ("prior_prob", "eta", "gamma", "decay", "seed"),
        "LazyBeliefEvaluator": ("prior_prob",),
        "TheoryOfMindEngine": (),
        "SwarmBeliefAggregator": ("trim_fraction",),
    },
    "epistemic/planner.py": {
        "binary_entropy": ("p",),
        "expected_information_gain": ("prior_p", "likelihood_true", "likelihood_false"),
        "EPCPPlanner": ("epistemic_weight", "shrinkage_c", "risk_penalty", "seed"),
        "ThompsonPlanner": ("seed",),
    },
    "epistemic/unified_world.py": {
        "UnifiedWorldModel": ("mdl_kappa", "min_interventions"),
    },
    "epistemic/unified_planner.py": {
        "UnifiedActiveInferencePlanner": ("epistemic_weight", "shrinkage_c", "risk_penalty", "seed"),
    },
    "epistemic/constitution.py": {
        "EpistemicConstitutionMixin": (),
    },
    "epistemic/organism.py": {
        "CognitiveOrganism": ("db_path", "seed", "epistemic_weight", "shrinkage_c", "mdl_kappa", "use_mdl", "planner_mode", "use_bayesian_trust", "reconciliation_authorizer"),
    },
    "epistemic/self_improve.py": {
        "SelfImprovementEngine": ("organism", "min_score_gain"),
    },
    "cognition/goals.py": {"generate": ("state",), "score": ("g", "state"), "queue": ("candidates", "k")},
    "cognition/plan.py": {"expand": ("goal", "state"), "dry_run": ("steps", "state")},
    "cognition/verify.py": {
        "Verdict": ("pass_", "reason"), "check": ("artifact", "criteria"),
        "validate": ("criteria",),
        "synthesize_and_verify_tool": ("spec_name", "expr_source", "test_cases"),
        "red_team_prompt_injection": ("text",),
    },
    "cognition/evaluator_catalog.py": {
        "resolve": ("case_id",),
        "case_ids": (),
        "fingerprint": (),
        "evaluate": ("records",),
        "evaluate_case": ("case_id", "path", "observed_bytes"),
    },
    "environments/scienceworld.py": {
        "Episode": ("step_limit", "server_path", "record_experience"),
    },
    "environments/benchmark.py": {
        "manifest": ("task_name",),
        "official_manifest": ("task_name", "seeds", "step_limit"),
        "random_control": ("task_name", "variations", "seeds", "step_limit"),
        "summarize": ("task_name", "episodes"),
        "compare": ("candidate", "baseline", "minimum_mean_score_gain"),
    },
    "environments/scienceworld_pilot.py": {
        "manifest": (),
        "collect_training_demonstrations": (),
        "run_pilot": (),
        "NearestNeighborPolicy": ("demonstrations", "seed"),
    },
    "cognition/tasks.py": {"parse": ("message",), "dequeue": ("messages",), "reprioritize_milestones": ("milestones", "completed", "failed")},
    "cognition/critic.py": {"review": ("trace", "outcome")},
    "cognition/world_model.py": {
        "capture": ("step",),
        "observe": ("before", "action", "after", "outcome"),
        "predict": ("before", "action"),
        "simulate": ("before", "action", "sample"),
        "rollout": ("before", "actions", "max_branches"),
        "scope": ("before", "action"),
        "calibrate": (),
        "hypothesize": ("action", "min_support"),
        "select_experiment": ("hypothesis_report",),
        "evaluate_hypothesis": ("hypothesis",),
        "assess_intervention": ("action", "min_support"),
    },
    "senses/fs.py": {"list": ("p",), "read": ("p",), "stat": ("p",)},
    "senses/web.py": {"fetch": ("url",)},
    "senses/papers.py": {"search": ("q",), "search_page": ("q", "start"), "fetch": ("id",)},
    "senses/user.py": {"pending": (), "reply": ("text",)},
    "hands/exec.py": {"run": ("step", "state", "action_executor", "action_id")},
    "hands/sandbox.py": {"confine": ("path",), "allow": ("op",)},
    "hands/checkpoint.py": {
        "save": ("state",),
        "restore": ("id",),
        "list": (),
        "protect": ("checkpoint_id",),
        "protected": (),
        "unprotect": ("checkpoint_id",),
    },
    "hands/rollback.py": {"undo": ("checkpoint_id",)},
    "body/watchdog.py": {"arm": (), "trip": ("reason",)},
    "body/budget.py": {"spend": ("n",), "remaining": (), "replenish": ()},
    "body/lifecycle.py": {"advance": ("state",), "rest": ("state",)},
    "body/health.py": {"sample": (), "degraded": ()},
    "self/model.py": {
        "update": ("observation",),
        "describe": (),
        "procedures": (),
        "capabilities": (),
        "identity_report": (),
        "identity_snapshot": ("label",),
        "identity_audit": (),
    },
    "self/narrative.py": {"append": ("event",), "read_recent": ()},
    "self/journal.py": {"write": ("entry",)},
    "self/docs.py": {"render": ("state",)},
    "self/capabilities.py": {
        "scorecard": (), "render": (), "main": ("argv",),
    },
    "research/extract.py": {"text": ("pdf_bytes",), "claims": ("text",)},
    "research/beliefs.py": {
        "assert_": ("claim", "source", "confidence"),
        "contradict": ("claim",),
        "revision": ("confidence", "outcomes", "prior_weight"),
        "revision_for_fact": ("fact_id", "prior_weight"),
        "resolve": ("fact_id", "outcome", "source", "state"),
        "calibration": (),
    },
    "research/explore.py": {"next_question": (), "read": ("question", "tick", "checkpoint_id", "known_sources"), "challenge": ("fact_id", "tick", "checkpoint_id", "known_sources")},
    "research/social.py": {
        "observe": ("sender", "claim", "evidence_id"),
        "attribute_goal": ("sender", "goal", "evidence_id"),
        "assess_trust": ("sender", "outcomes"),
        "describe": ("sender",),
    },
    "self/improvement.py": {
        "propose": ("title", "mechanism", "experiment"),
        "evaluate": ("proposal_id", "evaluation"),
        "promote": ("proposal_id", "authority"),
        "get": ("proposal_id",),
    },
    "comms/report.py": {"digest": ("state",)},
    "runtime/actions.py": {
        "action_journal_path": ("data_root",),
        "ActionOutcomeUnknown": ("action_id", "message", "checkpoint_id"),
        "ActionInProgress": ("action_id",),
        "ActionRecoveryRequired": ("action_id",),
        "ActionRequest": ("action_id", "adapter_id", "payload", "idempotency_key", "attempt", "effect_guarantee", "guarantee_evidence", "episode_scope_id"),
        "ActionReceipt": ("action_id", "status", "result"),
        "ActionReconciliation": ("resolution", "evidence", "result"),
        "ActionAdapter": ("args", "kwargs"),
        "ReconciliationAuthorizer": ("args", "kwargs"),
        "ActionExecutor": ("store", "reconciliation_authorizer"),
        "EnvironmentActionAdapter": ("environment",),
        "decode_environment_result": ("value",),
    },
    "runtime/versioning.py": {
        "parse_semver": ("version",),
        "compatible_version": ("requirement", "actual"),
        "state_digest": ("state_or_dict",),
        "diff_states": ("before", "after"),
        "migrate_state_payload": ("payload", "target_version", "migrations"),
        "compare_and_swap": ("read_fn", "write_fn", "expected_digest", "updater"),
    },
    "runtime/events.py": {
        "RuntimeEvent": ("seq", "sim_time", "wall_time", "topic", "payload", "trace_id", "span_id", "cause_seq"),
        "EventBus": ("log_path", "max_queue", "clock"),
    },
    "runtime/telemetry.py": {
        "StructuredLogger": ("log_path", "ring_size", "max_bytes", "redact_keys"),
        "MetricsRegistry": ("max_hist_samples",),
        "Tracer": ("clock", "metrics", "max_spans"),
    },
    "runtime/scheduler.py": {
        "SimulatedClock": ("start",),
        "split_seed": ("parent_seed", "labels"),
        "Scheduler": ("clock", "rate_limit_per_sec", "max_burst", "age_boost_per_sec", "max_pending"),
    },
    "runtime/plugins.py": {
        "PluginManifest": ("name", "version", "api_requirement", "permissions", "depends_on", "hooks"),
        "PluginManager": ("allowed_permissions", "api_version", "failure_limit"),
    },
    "runtime/transactions.py": {
        "TransactionCoordinator": ("data_root", "sandbox_root", "store", "failpoint_fn"),
    },
    "runtime/isolation.py": {
        "kernel_isolation_capabilities": (),
        "SandboxQuota": ("max_files", "max_total_bytes"),
        "run_isolated": ("argv", "cwd", "timeout", "cpu_seconds", "memory_mb", "max_file_mb", "max_fds", "kernel_sandbox"),
    },
    "runtime/repro.py": {
        "capture_manifest": ("seed", "config", "code_root"),
        "verify_reproducibility": ("run_fn", "seed", "repeats"),
    },
    "runtime/diagnostics.py": {
        "profile_callable": ("fn", "args", "kwargs", "top_n"),
        "diff_checkpoints": ("cp_a", "cp_b"),
        "bisect_checkpoints": ("cp_ids", "predicate_fn"),
        "verify_event_replay": ("genesis_state", "event_records", "apply_fn", "expected_final_digest"),
        "export_debug_bundle": ("out_dir", "kernel"),
    },
    "runtime/bench.py": {
        "run_benchmarks": ("n_files", "n_events", "n_tasks"),
        "main": ("argv",),
    },
    "runtime/kernel.py": {
        "RuntimeKernel": ("data_root", "sandbox_root", "seed", "use_sim_clock", "allowed_permissions", "reconciliation_authorizer", "db_path"),
    },
    "embodiment/filesystem.py": {
        "FilesystemSession": ("sandbox_root", "read_only"),
    },
    "embodiment/terminal.py": {
        "VT100Screen": ("rows", "cols"),
        "TerminalSession": ("sandbox_root", "shell", "rows", "cols", "timeout", "kernel_sandbox"),
    },
    "embodiment/network.py": {
        "validate_public_url": ("url", "allow_private", "allowed_schemes"),
        "sign_webhook": ("secret", "payload_bytes", "timestamp"),
        "verify_webhook": ("secret", "payload_bytes", "signature", "timestamp", "tolerance_s"),
        "openapi_to_tool_specs": ("spec",),
        "aws_sigv4_headers": ("method", "host", "path", "query", "headers", "payload", "region", "service", "access_key", "secret_key", "amz_date"),
        "HttpClient": ("timeout", "max_bytes", "max_retries", "allow_private", "failure_limit"),
        "CloudStorageClient": ("root_dir", "endpoint", "access_key", "secret_key", "region"),
    },
    "embodiment/browser.py": {
        "chromium_available": (),
        "BrowserSession": ("sandbox_root", "backend", "allow_private", "timeout"),
    },
    "embodiment/desktop.py": {
        "build_uinput_setup_packet": ("name", "vendor", "product", "version"),
        "probe_uinput_capabilities": (),
        "probe_desktop_capabilities": (),
        "extract_set_of_mark": ("widgets", "width", "height"),
        "DesktopSession": ("sandbox_root", "mode", "width", "height"),
    },
    "embodiment/sensors.py": {
        "SensorFrame": ("timestamp_ns", "frame_id", "seq", "modality", "data", "quality", "metadata"),
        "probe_hardware_sensors": (),
        "encode_ppm": ("width", "height", "rgb_bytes"),
        "decode_ppm": ("ppm_bytes",),
        "analyze_rgb_frame": ("width", "height", "rgb_bytes", "prev_rgb_bytes", "target_rgb", "color_tol"),
        "synthesize_tone": ("freq_hz", "duration_s", "sample_rate", "amplitude"),
        "encode_wav_pcm16": ("samples", "sample_rate"),
        "decode_wav_pcm16": ("wav_bytes",),
        "analyze_audio_pcm": ("samples", "sample_rate", "vad_dbfs_thresh"),
        "encode_linux_input_mt_events": ("frames",),
        "decode_linux_input_events": ("raw_bytes",),
        "recognize_touch_gestures": ("syn_frames", "swipe_min_px"),
        "analyze_lidar_scan": ("ranges", "min_safe_dist"),
        "CameraSensor": ("device", "frame_id"),
        "AudioSensor": ("device", "sample_rate", "frame_id"),
        "TouchSensor": ("frame_id",),
        "MediaStreamRing": ("max_frames",),
    },
    "embodiment/robotics.py": {
        "se2_transform": ("x", "y", "theta"),
        "se3_transform": ("x", "y", "z", "roll", "pitch", "yaw"),
        "planar_fk": ("link_lengths", "joint_angles", "base_xy", "base_theta"),
        "planar_ik": ("link_lengths", "target_xy", "initial_angles", "base_xy", "base_theta", "max_iters", "tol", "damping"),
        "PIDController": ("kp", "ki", "kd", "u_min", "u_max", "i_clamp"),
        "ActuatorSpec": ("name", "q_min", "q_max", "v_max", "tau_max"),
        "SafeActuatorBus": ("specs", "watchdog_timeout_s"),
        "VisualServoController": ("kp_x", "kp_y", "max_step", "deadband"),
        "safety_envelope_check": ("joint_angles", "joint_limits", "velocities", "max_vel"),
    },
    "embodiment/world.py": {
        "EmbodimentEnv": ("step_limit",),
    },
    "embodiment/tools.py": {
        "ToolSpec": ("name", "capability", "description", "required_args", "mutating"),
        "EmbodimentToolBus": ("sandbox_root", "data_root", "kernel", "allow_private_net", "allowed_capabilities"),
    },
    "embodiment/bench.py": {
        "run_benchmarks": (),
        "main": ("argv",),
    },
    "perception/modalities.py": {
        "Percept": ("modality", "timestamp_ns", "entity_id", "pos", "value", "precision", "saliency", "confidence", "features", "provenance"),
        "VisionCortex": ("min_blob_pixels", "color_distance_thresh"),
        "AuditoryCortex": ("sample_rate", "n_bands", "onset_flux_thresh"),
        "LanguageCortex": (),
    },
    "perception/temporal_tracking.py": {
        "ObjectPermanenceTracker": ("process_noise", "meas_noise", "gate_chi2", "existence_decay", "max_missed"),
        "EventDetector": ("cusum_thresh", "drift", "z_onset_thresh"),
        "TemporalPerceptor": ("simultaneous_ns", "max_events"),
    },
    "perception/scene.py": {
        "SceneGraphBuilder": ("near_dist",),
        "AffordanceDetector": ("reach_radius", "safe_clearance"),
        "AttentionRouter": ("bandwidth_budget", "sal_weight", "goal_weight", "anom_weight"),
        "BayesianPerceptionFusion": ("chi2_gate",),
        "PerceptualAnomalyDetector": ("z_thresh", "freeze_window", "cross_modal_z"),
    },
    "perception/cortex.py": {
        "PerceptualCortex": ("bandwidth_budget", "reach_radius", "safe_clearance"),
    },
    "representation/spaces.py": {
        "LatentSpace": ("input_dim", "latent_dim", "lr"),
        "SymbolicSpace": ("dim", "seed"),
        "SymbolTable": (),
        "ConceptSpace": ("latent_dim", "min_variance"),
    },
    "representation/graphs.py": {
        "KnowledgeGraph": (),
        "EpisodicTraceStore": ("max_traces",),
        "StateAbstractor": ("bucket_width",),
    },
    "representation/schemas.py": {
        "FrameSchema": ("name", "slots", "defaults", "constraints", "preconditions", "effects"),
        "SchemaLibrary": (),
        "ProceduralSchema": ("name", "params", "preconditions", "steps", "effects", "support", "successes"),
        "ProcedureInducer": ("min_support",),
    },
    "representation/cortex.py": {
        "RepresentationCortex": ("latent_dim", "vsa_dim", "seed", "max_traces"),
    },
    "learning/parametric.py": {
        "OnlineLinearLearner": ("input_dim", "output_dim", "task", "lr", "l2", "grad_clip", "ewc_lambda"),
        "MLPNetwork": ("input_dim", "hidden_dim", "output_dim", "task", "lr", "l2", "grad_clip", "seed"),
        "StreamingKMeans": ("n_clusters", "dim", "lr", "seed"),
        "ContrastivePredictiveLearner": ("obs_dim", "latent_dim", "lr", "l2", "seed"),
        "SharedTrunkMultitaskLearner": ("input_dim", "hidden_dim", "lr", "l2", "seed"),
        "ReptileMetaLearner": ("input_dim", "hidden_dim", "output_dim", "task", "meta_lr", "inner_lr", "inner_steps", "seed"),
    },
    "learning/interactive.py": {
        "TemporalDifferenceLearner": ("n_actions", "feature_dim", "lr", "gamma", "trace_decay", "epsilon", "seed"),
        "ActorCriticLearner": ("n_actions", "feature_dim", "actor_lr", "critic_lr", "gamma", "seed"),
        "DAggerImitationLearner": ("feature_dim", "n_actions", "lr", "beta_decay", "seed"),
        "MasteryCurriculumScheduler": ("task_tiers", "mastery_threshold", "regress_threshold", "window"),
        "PrototypicalFewShotLearner": ("feature_dim", "temperature"),
        "AttributeZeroShotLearner": ("feature_dim", "attr_dim", "lr", "l2"),
        "InterventionalCausalLearner": ("feature_dim", "outcome_dim", "task", "lr", "l2"),
        "ActiveQuerySelector": ("strategy",),
    },
    "learning/continual.py": {
        "ContinualLearner": ("input_dim", "hidden_dim", "output_dim", "task", "lr", "ewc_lambda", "replay_capacity", "seed"),
        "SelfImprovingLearner": ("min_val_gain",),
        "CurriculumGenerator": ("ema_alpha", "low_thresh", "high_thresh"),
    },
    "learning/cortex.py": {
        "LearningCortex": ("obs_dim", "latent_dim", "n_actions", "n_clusters", "seed"),
    },
    "reasoning/abduction_analogy.py": {
        "AbductiveReasoner": ("max_depth", "default_cost"),
        "AnalogicalMapper": ("beam_width",),
        "CreativeSynthesizer": ("seed",),
    },
    "reasoning/formal_hybrid.py": {
        "TemporalSpatialReasoner": (),
        "DeonticLegalReasoner": (),
        "MathematicalScientificReasoner": (),
    },
    "reasoning/cortex.py": {
        "ReasoningCortex": ("max_abduction_depth", "beam_width"),
    },
    "unified_organism.py": {
        "UnifiedOrganism": ("data_root", "sandbox_root", "seed", "obs_dim", "latent_dim", "n_actions", "reconciliation_authorizer", "db_path"),
    },
    "continuous_organism.py": {
        "ContinuousCognitiveDaemon": ("organism", "telemetry_dir", "consolidate_interval_s", "audit_interval_s", "research_fn", "research_interval_s"),
    },
    "config.py": {"settings": ("env",)},
    "storage.py": {
        "fsync_directory": ("path",),
        "mkdir_durable": ("path",),
        "advisory_file_lock": ("path",),
        "atomic_write_text": ("path", "text", "encoding"),
        "atomic_write_bytes": ("path", "data"),
    },
    "main.py": {"main": ("argv",)},
}

# Instance methods, `self` included because they are read off the class.
METHODS = {
    ("core/rng.py", "Rng"): {
        "choice": ("self", "seq"),
        "pick": ("self", "seq"),
        "float": ("self", "lo", "hi"),
        "weighted": ("self", "items", "weights"),
    },
    ("cognition/verify.py", "Verdict"): {"__init__": ("self", "pass_", "reason")},
    ("environments/scienceworld.py", "Episode"): {
        "reset": ("self", "task_name", "variation", "simplifications"),
        "benchmark_metadata": ("self", "task_name"),
        "gold_action_sequence": ("self", "task_name", "variation", "simplifications"),
        "actions": ("self",),
        "step": ("self", "action"),
        "close": ("self",),
        "__enter__": ("self",),
        "__exit__": ("self", "exc_type", "exc_value", "traceback"),
    },
    ("environments/scienceworld_pilot.py", "NearestNeighborPolicy"): {
        "select_action": ("self", "observation", "valid_actions"),
    },
}

NON_STDLIB_ALLOWED = {
    ("research/extract.py", "pypdf"),
    ("environments/scienceworld.py", "scienceworld"),
    ("envs/base.py", "gymnasium"),
    ("envs/causal_lab.py", "gymnasium"),
    ("envs/catalyst_lab.py", "gymnasium"),
    ("envs/scienceworld_env.py", "gymnasium"),
    ("envs/code_arena.py", "gymnasium"),
    ("envs/social_arena.py", "gymnasium"),
    ("epistemic/causal.py", "networkx"),
    ("epistemic/causal.py", "scipy"),
    ("epistemic/causal.py", "z3"),
}

RANDOMNESS_MARKERS = (
    "import random",
    "from random",
    "import secrets",
    "from secrets",
    "urandom",
    "numpy.random",
    "uuid4",
)

CONTRACT_SECTIONS = ("**Purpose:**", "**Signature:**", "**Inputs:**", "**Outputs:**",
                     "**Failure modes:**", "**Invariant:**")


def module_name(rel):
    return "marrow." + rel.removesuffix(".py").replace("/", ".")


def imports_of(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found


class TestSignatures(unittest.TestCase):
    def test_signature_table_covers_every_module(self):
        self.assertEqual(set(SIGNATURES), set(MODULES))

    def test_public_params_match_contract(self):
        for rel, expected in SIGNATURES.items():
            mod = importlib.import_module(module_name(rel))
            for name, params in expected.items():
                with self.subTest(module=rel, name=name):
                    obj = getattr(mod, name)
                    got = tuple(inspect.signature(obj).parameters)
                    self.assertEqual(got, params)

    def test_method_params_match_contract(self):
        for (rel, cls_name), methods in METHODS.items():
            cls = getattr(importlib.import_module(module_name(rel)), cls_name)
            for name, params in methods.items():
                with self.subTest(module=rel, cls=cls_name, method=name):
                    got = tuple(inspect.signature(getattr(cls, name)).parameters)
                    self.assertEqual(got, params)

    def test_no_extra_public_callables(self):
        for rel, expected in SIGNATURES.items():
            mod = importlib.import_module(module_name(rel))
            got = {
                name
                for name in dir(mod)
                if not name.startswith("_")
                and getattr(getattr(mod, name), "__module__", None) == mod.__name__
                and callable(getattr(mod, name))
            }
            with self.subTest(module=rel):
                self.assertEqual(got, set(expected))


class TestContracts(unittest.TestCase):
    def test_every_module_has_a_contract(self):
        for rel in MODULES:
            with self.subTest(module=rel):
                self.assertTrue((CONTRACTS / rel).with_suffix(".md").is_file())

    def test_every_contract_has_all_sections(self):
        for rel in MODULES:
            text = (CONTRACTS / rel).with_suffix(".md").read_text()
            for section in CONTRACT_SECTIONS:
                with self.subTest(module=rel, section=section):
                    self.assertIn(section, text)

    def test_no_orphan_contracts(self):
        expected = {(rel.removesuffix(".py") + ".md") for rel in MODULES}
        found = {p.relative_to(CONTRACTS).as_posix() for p in CONTRACTS.rglob("*.md")}
        self.assertEqual(found, expected)


class TestStandingRules(unittest.TestCase):
    def test_imports_are_stdlib_except_documented_optional_dependencies(self):
        stdlib = set(sys.stdlib_module_names)
        for rel in MODULES:
            for name in imports_of(ROOT / rel):
                if name == "marrow":
                    continue
                with self.subTest(module=rel, imported=name):
                    if (rel, name) in NON_STDLIB_ALLOWED:
                        continue
                    self.assertIn(name, stdlib)

    def test_pypdf_is_never_imported_at_module_import_time(self):
        # extract.py may name pypdf, but only inside the function body, so the
        # tree imports cleanly on a bare stdlib install.
        for rel in MODULES:
            if rel == "research/extract.py":
                continue
            with self.subTest(module=rel):
                self.assertNotIn("pypdf", (ROOT / rel).read_text())

    def test_scienceworld_is_only_imported_when_constructing_episode(self):
        tree = ast.parse(
            (ROOT / "environments/scienceworld.py").read_text(),
            filename="environments/scienceworld.py",
        )
        for node in tree.body:
            if isinstance(node, ast.Import):
                imported = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported = [(node.module or "").split(".")[0]]
            else:
                imported = []
            with self.subTest(node=type(node).__name__):
                self.assertNotIn("scienceworld", imported)

    def test_only_rng_touches_randomness(self):
        for rel in MODULES:
            if rel == "core/rng.py":
                continue
            source = (ROOT / rel).read_text()
            for marker in RANDOMNESS_MARKERS:
                with self.subTest(module=rel, marker=marker):
                    self.assertNotIn(marker, source)

    def test_no_module_imports_the_test_suite(self):
        for rel in MODULES:
            with self.subTest(module=rel):
                self.assertNotIn("tests", imports_of(ROOT / rel))


class TestArchitecturalInvariants(unittest.TestCase):
    def test_verifier_is_isolated_from_planner_and_executor(self):
        src = (ROOT / "cognition/verify.py").read_text()
        tree = ast.parse(src, filename="cognition/verify.py")
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        for forbidden in ("marrow.cognition.goals", "marrow.cognition.plan", "marrow.hands.exec", "marrow.epistemic"):
            self.assertFalse(any(mod.startswith(forbidden) for mod in imported), forbidden)

    def test_environments_never_import_cognition_or_epistemic_policies(self):
        for rel in MODULES:
            if not rel.startswith(("envs/", "environments/")):
                continue
            text = (ROOT / rel).read_text()
            self.assertNotIn("marrow.epistemic", text)
            self.assertNotIn("marrow.cognition.goals", text)
            self.assertNotIn("marrow.cognition.plan", text)

    def test_epistemic_planners_do_not_access_private_environment_oracles(self):
        for rel in (
            "unified_organism.py",
    "continuous_organism.py",
            "epistemic/planner.py",
            "epistemic/unified_world.py",
            "epistemic/unified_planner.py",
            "epistemic/hypotheses.py",
            "epistemic/abstraction.py",
            "epistemic/causal.py",
            "epistemic/counterfactual.py",
            "epistemic/text_grounding.py",
            "epistemic/beliefs_v2.py",
        ):
            tree = ast.parse((ROOT / rel).read_text(), filename=rel)
            attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
            for forbidden in ("_objects", "oracle_metrics", "gold_action_sequence"):
                self.assertNotIn(forbidden, attrs, f"{rel} accessed {forbidden}")
