"""The module that defines each public name of a package.

Written by ``tools/generate_name_table.py``; do not edit. ``uncertis._on_demand``
explains what the table is for.

References:
    [REF-PEP-562].

"""

from __future__ import annotations

from typing import Final

#: Package, defining module, names.
MODULES: Final[dict[str, dict[str, str]]] = {
    "uncertis.core": {
        "uncertis.core.arithmetic": (
            "ArithmeticReport UnsoundArithmeticError check_arithmetic "
            "require_arithmetic"
        ),
        "uncertis.core.batch": (
            "AskTellSession BatchModel EvaluationRequest batch_from_pointwise request "
            "run_procedure scalar_outputs vector_outputs"
        ),
        "uncertis.core.campaign_report": (
            "CAMPAIGN_REPORT_KIND CAMPAIGN_REPORT_REQUIRED_SECTIONS "
            "CAMPAIGN_REPORT_VERSION CampaignReport CampaignReportError "
            "Preregistration PreregistrationCheck PreregistrationError "
            "SAMPLE_SIZE_RULE_KEY campaign_report_from_stored check_preregistration "
            "evaluate_sample_size_rule load_stored_campaign_report "
            "validate_campaign_report"
        ),
        "uncertis.core.evidence_records": (
            "DesignCandidate ObservationBatch RECORD_SCHEMA_VERSION ResultEvidence "
            "canonical_json sha256_digest"
        ),
        "uncertis.core.kernels": (
            "KernelMismatchError KernelReport kernel_report use_kernels"
        ),
        "uncertis.core.observation_protocols": (
            "CapabilityDeclaring CovarianceLike CovarianceOperator "
            "ObservationIdentifiers ObservationLikelihood ObservationModel "
            "ObservationSimulator RestrictableObservation ScoredObservationModel "
            "SolvableCovariance SubsettableCovariance covariance_capabilities "
            "observation_capabilities"
        ),
        "uncertis.core.parallel_executor": (
            "BLOCK_RNG_RULE BlockAttempt BlockExecutionError BlockRun "
            "BlockRunCancelled BlockTimeout CHECKPOINT_SCHEMA_VERSION CancelToken "
            "CheckpointError CheckpointStatus THREAD_CAP_VARIABLES block_ranges "
            "block_seed block_stream checkpoint_status merge_tree run_blocks"
        ),
        "uncertis.core.protocols": (
            "ContinuousProbabilityLaw CumulativeDistribution DiscreteProbabilityLaw "
            "HasDimension HasMeanAndVariance HazardFunction LogProbabilityDensity "
            "LogProbabilityMassFunction MultivariateLogDensity MultivariateLogMass "
            "MultivariateMoments MultivariateSampler ProbabilityDensity "
            "ProbabilityMassFunction QuantileFunction SurvivalFunction"
        ),
        "uncertis.core.random_streams": (
            "RandomStream derive_seed resolve_stream splitmix64"
        ),
        "uncertis.core.resource_records": (
            "RESOURCE_RECORD_SCHEMA_VERSION ResourceRecord RssSnapshot "
            "measure_resources rss_snapshot"
        ),
        "uncertis.core.scales": (
            "Meaningfulness ScaleEvidence ScaleType WEAKEST_SCALE is_admissible "
            "meaningfulness"
        ),
        "uncertis.core.seed_lineage": "SeedLineage run_named_tasks",
        "uncertis.core.solver_status": (
            "BREAKDOWN BUDGET_EXHAUSTED CANCELLED CERTIFIED_STATUSES CONVERGED "
            "INFEASIBLE_CERTIFIED INVALID_STRUCTURE MAX_ITERATIONS NONDIFFERENTIABLE "
            "NONFINITE SINGULAR STAGNATION STATUSES SUCCESS_STATUSES "
            "SUSPECTED_INFEASIBLE StatusAudit StatusOccurrence UNBOUNDED_CERTIFIED "
            "UNSUPPORTED audit_status_strings is_certified is_status is_success "
            "map_external_status"
        ),
        "uncertis.core.stability": (
            "MODULE_STABILITY PACKAGE_STABILITY Stability deprecated package_stability"
        ),
        "uncertis.core.timescales": (
            "TimeScale TimeStamp convert_timestamp elapsed_seconds"
        ),
        "uncertis.core.units": (
            "BASE_DIMENSIONS Dimension QuantityValue SI_PREFIXES TEMPERATURE "
            "TEMPERATURE_DIFFERENCE UNIT_REGISTRY Unit amplitude_level_db "
            "check_compatible conversion_map convert_covariance convert_value "
            "difference_unit parse_unit power_level_db quantity_difference "
            "quantity_sum unit"
        ),
        "uncertis.core.validation": (
            "coerce_finite_sample require_finite_complex require_finite_real "
            "require_non_negative_finite_real require_probability"
        ),
    },
    "uncertis.dynamics": {
        "uncertis.dynamics.barriers": (
            "BarrierCertificate ReachProbabilityBound bound_reach_probability "
            "find_barrier"
        ),
        "uncertis.dynamics.continuation": (
            "ContinuationError Curve CurveEvent CurvePoint trace_curve"
        ),
        "uncertis.dynamics.equilibria": (
            "Bifurcation Equilibrium EquilibriumBranch continue_equilibria "
            "find_equilibrium fold_coefficient hopf_coefficient"
        ),
        "uncertis.dynamics.exponents": (
            "LyapunovSpectrum lyapunov_spectrum map_lyapunov_spectrum"
        ),
        "uncertis.dynamics.manifolds": (
            "ManifoldChart orbit_manifold_seeds parameterize_manifold"
        ),
        "uncertis.dynamics.orbits": (
            "OrbitBifurcation OrbitFamily PeriodicOrbit continue_periodic_orbits "
            "continue_symmetric_orbits find_periodic_orbit find_symmetric_orbit "
            "orbit_from_hopf"
        ),
        "uncertis.dynamics.stability": (
            "AttractionRegion LyapunovCertificate find_lyapunov_function "
            "region_of_attraction"
        ),
        "uncertis.dynamics.transport": "FtleField PoincareMap ftle_field",
    },
    "uncertis.dynamics.control": {
        "uncertis.dynamics.control.direct": "ControlSolution solve_by_collocation",
        "uncertis.dynamics.control.dynamic_programming": "FeedbackLaw solve_hjb",
        "uncertis.dynamics.control.indirect": "Extremal solve_extremal",
        "uncertis.dynamics.control.information": (
            "ControlInformation information_for_control least_data_rate"
        ),
        "uncertis.dynamics.control.problem": "OptimalControlProblem",
        "uncertis.dynamics.control.riccati": (
            "RiccatiSolution solve_continuous_riccati solve_discrete_riccati"
        ),
        "uncertis.dynamics.control.safety_filter": "SafeInput SafetyFilter",
        "uncertis.dynamics.control.steering": "SteeringPlan steer",
        "uncertis.dynamics.control.stochastic": (
            "ChanceConstraint DistributionPlan LinearStochasticSystem "
            "steer_distribution"
        ),
        "uncertis.dynamics.control.structure": (
            "Accessibility ControlAffineSystem FeedbackLinearizability "
            "LinearizingFeedback LocalControllability Observability RelativeDegree "
            "accessibility feedback_linearizability observability relative_degree "
            "small_time_controllability"
        ),
        "uncertis.dynamics.control.tensor_feedback": (
            "ClosedLoop TensorFeedback solve_tensor_feedback"
        ),
        "uncertis.dynamics.control.trajectory": (
            "OptimalTrajectory optimize_trajectory runge_kutta_step"
        ),
    },
    "uncertis.dynamics.geometric": {
        "uncertis.dynamics.geometric.backward_error": "modified_hamiltonian",
        "uncertis.dynamics.geometric.hamiltonian": (
            "HamiltonianSystem PhaseTrajectory SYMPLECTIC_METHODS integrate_gauss "
            "integrate_symplectic"
        ),
        "uncertis.dynamics.geometric.lie_groups": (
            "RigidBody RigidBodyTrajectory integrate_on_group magnus_propagator "
            "rotation_exponential rotation_logarithm"
        ),
        "uncertis.dynamics.geometric.normal_form": (
            "BirkhoffNormalForm birkhoff_normal_form"
        ),
        "uncertis.dynamics.geometric.reorientation": "BodyPart JointedBody TurningPlan",
        "uncertis.dynamics.geometric.taylor_map": "symplectic_defect symplectic_map",
        "uncertis.dynamics.geometric.variational": (
            "VariationalIntegrator VariationalTrajectory"
        ),
    },
    "uncertis.dynamics.operators": {
        "uncertis.dynamics.operators.carleman": (
            "CarlemanMoments CarlemanSolution CarlemanSystem carleman_system"
        ),
        "uncertis.dynamics.operators.compression": (
            "CompressedOperator Forecast OperatorMode ResidualCheck SpectralDensity "
            "check_mode delay_vectors generator_operator koopman_operator"
        ),
        "uncertis.dynamics.operators.expanding": "ExpandingMap",
        "uncertis.dynamics.operators.feedback": (
            "LiftedAction LiftedController LiftedPlan"
        ),
        "uncertis.dynamics.operators.invariant": "InvariantDensity invariant_density",
        "uncertis.dynamics.operators.partitions": (
            "BoxTransitions CoherentSets MetastableSets box_transitions coherent_sets "
            "metastable_sets"
        ),
        "uncertis.dynamics.operators.predictor": (
            "LiftedPredictor PredictedTube lifted_predictor"
        ),
        "uncertis.dynamics.operators.rates": "RateBound rate_bounds",
        "uncertis.dynamics.operators.relaxation": "RelaxationRate relaxation_rate",
    },
    "uncertis.dynamics.reachability": {
        "uncertis.dynamics.reachability._decisions": "HeldInput",
        "uncertis.dynamics.reachability.arrival": "ArrivalTimes arrival_times",
        "uncertis.dynamics.reachability.invariant": (
            "InvariantRegion InvariantSet largest_invariant_region "
            "smallest_invariant_set"
        ),
        "uncertis.dynamics.reachability.linear": (
            "ControllableSets controllable_sets forward_sets"
        ),
        "uncertis.dynamics.reachability.nonlinear": (
            "DisturbedTube SafetyResult Verdict disturbed_tube verify_safety"
        ),
        "uncertis.dynamics.reachability.safe_region": "SafeRegion safe_region",
        "uncertis.dynamics.reachability.worst_case": (
            "WorstCaseOutput worst_case_output"
        ),
    },
    "uncertis.dynamics.reduction": {
        "uncertis.dynamics.reduction.affine": "SystemFamily",
        "uncertis.dynamics.reduction.balancing": "ReducedModel balanced_truncation",
        "uncertis.dynamics.reduction.memory": "MemoryStates memory_states with_memory",
        "uncertis.dynamics.reduction.parametric": (
            "ModelFamily SpaceFamily reduce_family"
        ),
        "uncertis.dynamics.reduction.projection": "Projection project",
        "uncertis.dynamics.reduction.systems": "LinearSystem",
    },
    "uncertis.dynamics.stochastic": {
        "uncertis.dynamics.stochastic.fields": (
            "FieldLikelihood FieldNoise FieldPaths ReactionPaths StochasticField "
            "TruncatedValue simulate_reaction"
        ),
        "uncertis.dynamics.stochastic.gradient_flow": (
            "QuantileFlow descend_free_energy"
        ),
        "uncertis.dynamics.stochastic.grid": "DiffusionGrid",
        "uncertis.dynamics.stochastic.process": (
            "DiffusionProcess PathEnsemble SCHEMES simulate_paths"
        ),
        "uncertis.dynamics.stochastic.stability": "almost_sure_rate mean_square_rate",
        "uncertis.dynamics.stochastic.tensor_grid": (
            "GridDensity TensorDiffusionGrid decorrelated"
        ),
    },
    "uncertis.dynamics.symmetry": {
        "uncertis.dynamics.symmetry.brackets": (
            "PoissonBracket canonical_bracket conserved_algebra lie_poisson_bracket "
            "poisson_bracket"
        ),
        "uncertis.dynamics.symmetry.conserved": (
            "ConservedQuantities ConservedQuantity conserved_quantities"
        ),
        "uncertis.dynamics.symmetry.fields": (
            "SignSymmetry SymmetryAlgebra sign_symmetries symmetries"
        ),
        "uncertis.dynamics.symmetry.observables": (
            "ClosedObservables Eigenfunction ExactValue closed_observables "
            "independent_start normal_start"
        ),
        "uncertis.dynamics.symmetry.systems": (
            "Definition PolynomialSystem polynomial_system"
        ),
    },
    "uncertis.engineering.aerospace": {
        "uncertis.engineering.aerospace.ascent": (
            "AscentResult AtmosphereState DispersionBudget DispersionEllipse "
            "DispersionInterval DragModel EARTH_MU EARTH_RADIUS GuidanceSpec "
            "InsertionWindow OrbitalElements StageSpec VehicleSpec ascent_model "
            "atmosphere coast_arc dispersion_budget dispersion_ellipse "
            "dispersion_intervals geometric_from_geopotential orbital_elements "
            "rocket_equation_delta_v simulate_ascent specific_energy stage_from_engine "
            "vertical_burn_closed_form"
        ),
        "uncertis.engineering.aerospace.attitude_estimation": (
            "AllanFit AllanResult AttitudeSimulation GradeRequirementResult "
            "GradeSobolResult GyroStarTrackerModel POINTING_SOURCES "
            "PointingBudgetResult SensorGrades SteadyStateAttitude "
            "allan_model_variance attitude_process_noise attitude_state_space "
            "fit_allan_noise grade_requirement_probability knowledge_sobol_ranking "
            "overlapping_allan_deviation pointing_budget simulate_attitude_error "
            "simulate_gyro_rate steady_state_attitude_closed_form "
            "steady_state_attitude_riccati"
        ),
        "uncertis.engineering.aerospace.avoidance_timing": (
            "AvoidanceDecision AvoidancePolicy PredictionError avoidance_correction "
            "avoidance_decision_time avoidance_policy avoidance_residual_risk"
        ),
        "uncertis.engineering.aerospace.combustion_instability": (
            "ChamberConfig EigenvalueSensitivities InstabilityProbabilityResult "
            "RayleighIndex ThermoacousticConvergenceError ThermoacousticMode "
            "acoustic_mode_guess dispersion_function eigenvalue_sensitivities "
            "instability_probability mode_shape rayleigh_index solve_mode "
            "thermoacoustic_model thermoacoustic_modes"
        ),
        "uncertis.engineering.aerospace.conjunction": (
            "ConjunctionProbability ConjunctionRealism DilutionAnalysis "
            "EncounterGeometry MonteCarloProbability PcSensitivity "
            "ScaleUncertaintyResult chan_series_probability collision_probability "
            "collision_probability_sensitivity conjunction_realism dilution_analysis "
            "encounter_plane_geometry foster_probability "
            "monte_carlo_collision_probability pc_under_scale_uncertainty "
            "plane_encounter"
        ),
        "uncertis.engineering.aerospace.correction_timing": (
            "CorrectionInterval CorrectionNoise correction_rate "
            "filtered_correction_rate optimal_correction_interval"
        ),
        "uncertis.engineering.aerospace.debris_risk": (
            "CumulativeFlux DualWallBallisticLimit DualWallRegime DualWallShield "
            "EpistemicFactors FluxFactorPosterior ImpactEnvironment PNPDistribution "
            "PenetrationRisk PowerLawBallisticLimit PowerLawFlux QuadraturePNP "
            "SingleWallShield Surface TabulatedFlux ThicknessDesign "
            "baseline_impact_count demonstration_dual_wall_limit demonstration_flux "
            "demonstration_single_wall_limit gamma_prior_from_mean_cv "
            "isotropic_angle_bins mean_pnp_gamma_flux mean_pnp_quadrature "
            "mmod_risk_model penetration_risk pnp_distribution required_thickness "
            "simulate_penetration_counts update_flux_factor"
        ),
        "uncertis.engineering.aerospace.engine_reliability": (
            "BetaMixture ClusterOutcomes ClusterUncertainty DemonstrationPlan "
            "EngineClusterModel GrowthAssessment LaunchVehicleDesign MixtureUpdate "
            "ReliabilityDistribution TimeOnTestPlan VehicleUncertainty "
            "assess_test_campaign bayesian_demonstration_confidence "
            "bayesian_demonstration_size cluster_reliability_distribution "
            "cluster_reliability_moments demonstration_plan equivalent_prior_tests "
            "exponential_test_time heritage_prior launch_event_tree "
            "nhpp_mission_reliability operating_characteristic "
            "predictive_pass_probability propagate_reliability reliability_lower_bound "
            "smallest_plan_for_producer_risk vehicle_outcome_probabilities "
            "vehicle_reliability vehicle_reliability_distribution "
            "weibull_demonstration_units"
        ),
        "uncertis.engineering.aerospace.entry": (
            "AllenEggersEntry EntryCorridor EntryResult EntryVehicle "
            "ExponentialAtmosphere HeatShield HeatShieldSizing SUTTON_GRAVES_EARTH_K "
            "entry_corridor entry_model heat_shield_sizing simulate_entry "
            "sutton_graves_heat_flux"
        ),
        "uncertis.engineering.aerospace.entry_reconstruction": (
            "BatchReconstruction EntryMeasurements EntryReconstructionSetup EntryTruth "
            "FilterReconstruction IdentifiabilityReport band_coverage "
            "reconstruct_entry_batch reconstruct_entry_filter "
            "simulate_entry_measurements synthesize_entry_truth"
        ),
        "uncertis.engineering.aerospace.health_monitoring": (
            "ConsistencyStudy CusumResult DetectionStudy EnginePhmSpec GlrResult "
            "HealthAssessment OperatingPoint PlantSimulation RulCalibration "
            "RulDistribution RulStudy StepFault assess_engine_health "
            "cusum_arl_numerical cusum_arl_siegmund cusum_monitor "
            "detection_operating_characteristic estimate_health "
            "filter_consistency_study glr_false_alarm_bound glr_mean_shift predict_rul "
            "rul_calibration rul_coverage_study simulate_plant "
            "wiener_first_passage_cdf wiener_first_passage_quantile"
        ),
        "uncertis.engineering.aerospace.hover_gain": (
            "HoverGains hover_feedback hover_gain_budget"
        ),
        "uncertis.engineering.aerospace.liquid_engine": (
            "AreaMachSolution DEMONSTRATION_MIXTURE_TABLE EnginePerformance "
            "MixtureRatioTable MixtureState PowerBalance PumpSpec SUMMERFIELD_RATIO "
            "area_ratio_from_mach characteristic_velocity divergence_factor "
            "exit_mach_from_area_ratio exit_pressure_ratio "
            "expansion_ratio_from_pressure_ratio ideal_rocket_performance "
            "limiting_thrust_coefficient liquid_engine_model power_balance pump_power "
            "separation_margin thrust_coefficient turbine_specific_work"
        ),
        "uncertis.engineering.aerospace.nozzle_cooling": (
            "BARTZ_COEFFICIENT ChannelGeometry CoolantProperties CoolingSolution "
            "DITTUS_BOELTER_COEFFICIENT GasProperties NozzleContour StationProfile "
            "WallCorrection WallNetworkSolution adiabatic_wall_temperature "
            "bartz_base_coefficient bartz_heat_transfer_coefficient "
            "bartz_property_correction conical_contour coolant_side_coefficient "
            "local_mach nozzle_cooling_model solve_regenerative_cooling "
            "solve_wall_network station_profile"
        ),
        "uncertis.engineering.aerospace.orbit_uncertainty": (
            "orbital_cubature_transform semi_major_axis_gradient"
        ),
        "uncertis.engineering.aerospace.orbital_decay": (
            "DecayResult LifetimeBounds MaximumAltitude NoncomplianceEstimate "
            "SolarActivity SyntheticThermosphere ballistic_coefficient "
            "demonstration_solar_activity demonstration_thermosphere "
            "exponential_lifetime_bounds maximum_compliant_altitude "
            "noncompliance_probability orbital_lifetime_model static_lifetime "
            "synthetic_noise_values"
        ),
        "uncertis.engineering.aerospace.power_budget": (
            "BinomialMixture ComponentBounds PowerBudgetState PowerDesign "
            "PowerLifetime PowerReliabilityEstimate RequiredPower array_power "
            "battery_capacity binomial_mixture_probability component_form_bounds "
            "critical_beta demonstration_design eclipse_duration eclipse_fraction "
            "orbital_period power_budget_model power_failure_probability "
            "power_lifetime required_bol_power string_failure_pmf"
        ),
        "uncertis.engineering.aerospace.reentry_casualty": (
            "CasualtyAssessment Fragment FragmentFate Material assess_reentry_casualty "
            "casualty_area cylinder_fragment demonstration_fragments "
            "demonstration_materials plate_fragment reentry_casualty_model "
            "simulate_fragment sphere_fragment"
        ),
        "uncertis.engineering.aerospace.relative_equilibria": (
            "EquilibriumModes GRAVITATIONAL_CONSTANT density_from_frequencies "
            "frequency_square_sum remaining_frequency rotating_equilibrium_modes"
        ),
        "uncertis.engineering.aerospace.shell_buckling": (
            "KnockdownComparison SP8007_COEFFICIENT SP8007_MAX_RADIUS_TO_THICKNESS "
            "SP8007_PHI_DIVISOR classical_buckling_load classical_buckling_stress "
            "compare_knockdowns design_thickness_for_reliability koiter_coefficient "
            "koiter_imperfection_for_knockdown koiter_knockdown "
            "koiter_knockdown_derivative lognormal_from_mean_cov "
            "probabilistic_knockdown shell_buckling_model sp8007_axial_knockdown "
            "sp8007_buckling_load sp8007_design_thickness weibull_from_mean_cov"
        ),
        "uncertis.engineering.aerospace.solid_motor": (
            "BatesGrain EndBurningGrain GrainGeometry NozzleFlowWarning "
            "SolidMotorParameters SolidMotorResult TubularGrain burn_rate "
            "burn_rate_coefficient chamber_rt equilibrium_pressure exit_mach_number "
            "ideal_thrust_coefficient klemmung simulate_solid_motor solid_motor_model"
        ),
        "uncertis.engineering.aerospace.station_keeping_bounds": (
            "OrbitCorrectionBounds accurate_correction_rate orbit_correction_bounds "
            "spiral_correction_rate"
        ),
        "uncertis.engineering.aerospace.station_keeping_certificate": (
            "ScaledOrbit certified_fuel_ceiling certified_fuel_floor "
            "enclose_scaled_orbit finite_time_fuel_floor"
        ),
        "uncertis.engineering.aerospace.station_keeping_floor": (
            "CorrectionBand CorrectionSchedule UnstableDeviationError "
            "least_correction_rate scheduled_correction_rate unstable_deviation_error"
        ),
        "uncertis.engineering.aerospace.station_keeping_impulses": (
            "ImpulseRule limited_correction_rate"
        ),
        "uncertis.engineering.aerospace.three_body": "LagrangePoint ThreeBodyProblem",
        "uncertis.engineering.aerospace.turbopump": (
            "DEMONSTRATION_VAPOUR_MODEL NpshBudget PumpDesign VapourPressureModel "
            "clausius_clapeyron_model line_loss_head "
            "minimum_tank_pressure_for_probability npsh_available "
            "npsh_required_from_suction_specific_speed npsh_required_from_thoma "
            "pump_operating_point suction_margin suction_specific_speed "
            "suction_specific_speed_dimensional "
            "suction_specific_speed_from_dimensional turbopump_cavitation_model"
        ),
        "uncertis.engineering.aerospace.velocity_hold": (
            "one_axis_position_gain velocity_hold_feedback velocity_hold_limit"
        ),
        "uncertis.engineering.aerospace.velocity_targeting": (
            "VelocityOnlyCorrection VelocityOnlyHold velocity_only_correction "
            "velocity_only_hold_error"
        ),
        "uncertis.engineering.aerospace.wind_loads": (
            "SYNTHETIC_DEMONSTRATION_WIND SyntheticWindField WindExtremeStudy "
            "WindLoadHistory WindReliabilityStudy relative_flow small_wind_slope "
            "wind_extreme_study wind_load_history wind_load_limit_state "
            "wind_loads_model wind_reliability_study"
        ),
    },
    "uncertis.engineering.cost": {
        "uncertis.engineering.cost.cost_risk": (
            "ConfidenceLevelRow CostRiskResult DEFAULT_LEVELS FAMILIES "
            "JointConfidenceLevel cost_for_joint_confidence cost_risk_analysis "
            "fit_total_distribution joint_confidence_level life_cycle_cost_risk"
        ),
        "uncertis.engineering.cost.discounting": (
            "COMPOUNDING annuity_factor capital_recovery_factor continuous_rate "
            "discount_factor equivalent_annual_cost escalate net_present_value "
            "nominal_rate present_value real_rate"
        ),
        "uncertis.engineering.cost.learning": (
            "LearningCurve LotApproximation THEORIES learning_exponent"
        ),
        "uncertis.engineering.cost.life_cycle": (
            "COST_CATEGORIES CostBreakdown CostElement LifeCycleCostModel"
        ),
        "uncertis.engineering.cost.maintenance": (
            "CorrectiveCost LifetimeLaw RenewalFunction ReplacementPolicyResult "
            "age_replacement_cost_rate expected_corrective_cost "
            "minimal_repair_overhaul optimize_age_replacement "
            "optimize_block_replacement optimize_periodic_overhaul "
            "periodic_overhaul_cost_rate renewal_function"
        ),
        "uncertis.engineering.cost.moments": "MomentTotal method_of_moments_total",
        "uncertis.engineering.cost.schedule_risk": (
            "Activity ActivityNetwork ActivityRisk ActivityTiming CORRELATION_KINDS "
            "CriticalPathResult DeadlineProbability FrontierPoint "
            "IsoConfidenceFrontier PertEstimate Precedence RELATION_KINDS "
            "ScheduleCostSamples ScheduleRiskEvent ScheduleRiskResult "
            "cost_schedule_frontier cost_schedule_samples critical_path "
            "joint_cost_schedule_confidence pert_estimate pert_three_point "
            "simulate_schedule"
        ),
        "uncertis.engineering.cost.spares": (
            "SparePlan expected_backorders minimum_spares optimal_spares "
            "protection_level spare_demand_mean spare_plan_cost"
        ),
        "uncertis.engineering.cost.unreliability": (
            "AlternativeEvaluation DesignAlternative FailureCostItem UnreliabilityCost "
            "compare_alternatives cost_effectiveness_ratio cost_of_unreliability "
            "discounted_rate_factor expected_failure_cost "
            "incremental_cost_effectiveness reliability_decision_problem"
        ),
    },
    "uncertis.engineering.fatigue": {
        "uncertis.engineering.fatigue.cracks": "Crack GrowthLaw",
        "uncertis.engineering.fatigue.cycles": (
            "CycleCount LoadCycle count_cycles turning_points"
        ),
        "uncertis.engineering.fatigue.inspections": (
            "DetectionCurve InspectionRisk inspection_risk"
        ),
        "uncertis.engineering.fatigue.life_curves": (
            "LifeCurve LifeCurveFit equivalent_range fit_life_curve"
        ),
    },
    "uncertis.engineering.reliability": {
        "uncertis.engineering.reliability.active_learning": (
            "AKMCSIteration AKMCSResult AKMCS_DESIGNS AKMCS_GP_REGULARIZATION ak_mcs"
        ),
        "uncertis.engineering.reliability.adaptive": (
            "CE_COVARIANCE_FLOOR CE_MAX_UNCOVERED_ELITE_FRACTION "
            "CE_MIN_FAILURE_ESS_FRACTION CE_MIN_MEAN_NORM CrossEntropyResult "
            "LineSamplingResult NoFailureObservedWarning "
            "cross_entropy_importance_sampling line_sampling"
        ),
        "uncertis.engineering.reliability.ak_subset": (
            "AKSSResult AKSSRound AKSS_GP_REGULARIZATION ak_ss"
        ),
        "uncertis.engineering.reliability.allocation": (
            "AllocationResult MettasCost agree_allocation arinc_allocation "
            "cost_optimal_allocation cost_optimal_series_allocation "
            "equal_apportionment feasibility_of_objectives"
        ),
        "uncertis.engineering.reliability.analysis": (
            "DirectReliabilityResult DirectionalSamplingResult LimitState "
            "LinearNormalFORMResult WeightedFailureResult "
            "estimate_directional_failure_probability estimate_failure_probability "
            "estimate_weighted_failure_probability linear_normal_form"
        ),
        "uncertis.engineering.reliability.bayesian_updating": (
            "BUSResult BUS_MARGIN BUS_SAMPLERS BUS_SCALED_LIKELIHOOD "
            "BUS_VIOLATION_TOLERANCE bus_limit_state bus_subset_simulation"
        ),
        "uncertis.engineering.reliability.certification": (
            "CERTIFICATION_MAX_SIZE CERTIFICATION_RULES CERTIFICATION_SCAN_PLATEAUS "
            "CertificationProbability CertificationSampleSize "
            "MovingParticlesCertification certification_margin "
            "certification_probability certification_sample_size "
            "moving_particles_certification_probability"
        ),
        "uncertis.engineering.reliability.chance_constraints": (
            "ChanceConstrainedResult DISTRIBUTION_FREE_INEQUALITIES ScenarioSampleSize "
            "ViolationCertificate certify_design certify_violation_frequency "
            "distribution_free_chance_margin normal_linear_chance_margin "
            "normal_linear_violation_probability scenario_confidence "
            "scenario_posterior_violation_bound scenario_sample_size "
            "scenario_violation_bound solve_chance_constrained"
        ),
        "uncertis.engineering.reliability.data": (
            "CrowAMSAAFit DemandFailureEstimate FailureRateBounds FailureRateEstimate "
            "SIDES TERMINATIONS crow_amsaa_fit demand_failure_probability "
            "demonstration_test_time failure_rate_bounds failure_rate_estimate "
            "success_run_sample_size"
        ),
        "uncertis.engineering.reliability.design_optimization": (
            "ConstrainedResult DesignVerification RBDOIteration RBDOResult "
            "VERIFICATION_METHODS minimize_constrained rbdo_double_loop rbdo_sora "
            "verify_design_reliability"
        ),
        "uncertis.engineering.reliability.design_points": (
            "MixtureImportanceResult MultiPointFORMResult MultipleDesignPointsResult "
            "bulge_value find_design_points mixture_importance_sampling "
            "multi_point_form"
        ),
        "uncertis.engineering.reliability.directional": (
            "DirectionalSimulationResult RADIUS_TAIL_PROBABILITY default_radius_max "
            "directional_simulation"
        ),
        "uncertis.engineering.reliability.improved_cross_entropy": (
            "ICE_COVARIANCE_FLOOR ICE_FAMILIES ICE_TARGET_CV "
            "ImprovedCrossEntropyResult improved_cross_entropy smoothing_scale"
        ),
        "uncertis.engineering.reliability.learning": (
            "BOUNDS_QUANTILE LEARNING_FUNCTIONS LEARNING_THRESHOLDS STOPPING_RULES "
            "bounds_satisfied learning_value probability_bounds select_learning_point "
            "stopping_satisfied"
        ),
        "uncertis.engineering.reliability.model_based": (
            "DesignParameterResult FORMResult InverseFORMResult ModelLimitState "
            "SORMResult correlated_importance design_for_target_beta form_hlrf "
            "generalized_reliability_index inverse_form paraboloid_probability "
            "principal_curvatures second_order_probabilities sorm"
        ),
        "uncertis.engineering.reliability.particles": (
            "MovingParticlesResult moving_particles moving_particles_interval"
        ),
        "uncertis.engineering.reliability.population_posterior": (
            "GaussianProcessPopulationPosterior PopulationPosterior "
            "SurrogatePopulationPosterior"
        ),
        "uncertis.engineering.reliability.reliability_sensitivity": (
            "FORMSensitivityResult FailureSobolResult ScoreSensitivityResult "
            "failure_indicator_sobol form_sensitivities "
            "form_sensitivities_finite_difference normal_input_limit_state "
            "normal_parameter_names normal_scores score_function_estimator "
            "score_function_monte_carlo score_function_subset"
        ),
        "uncertis.engineering.reliability.robust": (
            "BoxUncertainty EllipsoidalUncertainty RobustSupport SampledWorstCase "
            "ScenarioMinimaxResult minimize_scenario_maximum robust_affine_constraint "
            "robust_affine_support sampled_worst_case"
        ),
        "uncertis.engineering.reliability.sequential_importance": (
            "SequentialImportanceResult sequential_importance_sampling"
        ),
        "uncertis.engineering.reliability.simulation": (
            "AVAILABLE_METHODS DesignPointImportanceResult METHODS MethodComparison "
            "MethodComparisonRow ModelMonteCarloResult OPTIONAL_METHODS "
            "SUBSET_SAMPLERS SubsetSimulationResult compare_reliability_methods "
            "design_point_importance_sampling model_monte_carlo subset_simulation"
        ),
        "uncertis.engineering.reliability.splitting": (
            "OPTIMAL_LEVELS_PER_LOG OPTIMAL_LEVEL_EXPONENT OPTIMAL_LEVEL_PROBABILITY "
            "OptimalSplittingResult moving_particles_coefficient_of_variation "
            "optimal_splitting splitting_coefficient_of_variation"
        ),
        "uncertis.engineering.reliability.systems": (
            "SeriesSystemBounds SystemReliabilityResult bivariate_normal_cdf "
            "gauss_legendre series_system_bounds system_failure_probability"
        ),
        "uncertis.engineering.reliability.time_variant": (
            "FirstPassageResult FirstPassageRow GaussianProcessModel HarmonicProcess "
            "Matern32Process PHI2Result first_passage_comparison "
            "first_passage_monte_carlo first_passage_subset_simulation "
            "phi2_outcrossing_probability phi2_outcrossing_rate phi2_time_variant "
            "rice_upcrossing_rate"
        ),
    },
    "uncertis.engineering.risk": {
        "uncertis.engineering.risk.conformity.nonnormal": (
            "AllConformance GaussianItems LookaheadDecision MeasurementErrorLaw "
            "NonNormalSpecificRisks SequentialConformityPlan SimulatedProbability "
            "VectorDecision VectorRetestChoice VectorRetestValue VectorSpec "
            "all_conform_probability equicorrelated_all_conform_probability "
            "global_risks_nonnormal items_common_correlation items_posterior "
            "lookahead_decision normal_error scale_mixture_error "
            "sequential_conformity_plan simulate_all_conform_probability "
            "specific_risks_nonnormal student_t_error uniform_error vector_best_retest "
            "vector_decision vector_retest_gain vector_retest_value"
        ),
        "uncertis.engineering.risk.conformity.retest": (
            "RetestCosts RetestProblem RetestRegion RetestValue retest_costs "
            "retest_region retest_value"
        ),
        "uncertis.engineering.risk.conformity.scalar": (
            "ConformityDecision ConformityResult NormalValueOfInformation "
            "PriorConformityRisks PriorSpecificRisks "
            "acceptance_limit_for_producer_risk conformance_probability "
            "decide_conformity effective_noise_variance global_conformity_risks "
            "global_conformity_risks_relative_noise normal_value_of_information "
            "specific_conformity_risks_relative_noise"
        ),
        "uncertis.engineering.risk.conformity.stopping": (
            "DiscreteConformityProblem DiscreteStoppingPlan NormalInverseGamma "
            "SimulatedCost SkewNormalError UnknownVarianceStopping concentrated_prior "
            "evaluate_discrete_policy global_risks_skew_normal "
            "optimal_stopping_discrete simulate_discrete_policy "
            "simulate_unknown_variance_policy specific_risks_skew_normal "
            "unknown_variance_stopping"
        ),
        "uncertis.engineering.risk.conformity.two_sided": (
            "InspectionOutcomes PairConformance PairGlobalRisks PairModel "
            "PairPosterior PriorDensityRisks TwoSidedDecision TwoSidedRetestValue "
            "TwoSidedSpec acceptance_upper_for_consumer_risk "
            "capability_conformance_probability central_fraction_for_conformance "
            "global_risks_for_prior_density inspection_outcomes "
            "measurement_capability_index pair_conformance_probabilities "
            "pair_global_risks pair_posterior two_sided_decision two_sided_retest_gain "
            "two_sided_retest_value"
        ),
        "uncertis.engineering.risk.decision.analysis": (
            "DecisionProblem PreposteriorAnalysis RiskMatrix"
        ),
        "uncertis.engineering.risk.decision.multi_parameter": (
            "ConformityRetestValue RegressionValue conformity_decision_problem "
            "conformity_retest_value linear_gaussian_evsi linear_gaussian_partial_evpi "
            "multi_parameter_partial_evpi regression_evsi"
        ),
        "uncertis.engineering.risk.decision.partial_evpi": (
            "ActionRegion NestedEvsi NestedEvsiBiasRow NestedEvsiExpectation "
            "RegressionEvpi ThreeActionDecision ThreeActionRegions ThreeActionSpec "
            "nested_evsi_bias_study nested_evsi_expectation nested_monte_carlo_evsi "
            "regression_partial_evpi three_action_decision three_action_regions"
        ),
        "uncertis.engineering.risk.decision.value_of_information": (
            "SampleSizeRow SampleSizeSearch ValueOfInformation "
            "beta_binomial_optimal_sample_size beta_binomial_pmf "
            "beta_binomial_value_of_information lognormal_optimal_sample_size "
            "lognormal_value_of_information normal_prior_value_of_information "
            "optimal_sample_size"
        ),
        "uncertis.engineering.risk.hazard.extremes": (
            "DeclusteredExceedances ExceedanceRate GEVFit GPDFit GPD_FAMILY "
            "MeanResidualLifePoint PeaksOverThresholdFit ReturnLevel "
            "ThresholdStabilityPoint block_maxima decluster_runs exceedance_rate "
            "fit_gev fit_gpd fit_pot gev_return_level gev_return_level_gradient "
            "mean_residual_life pot_return_level sample_l_moments threshold_excesses "
            "threshold_stability"
        ),
        "uncertis.engineering.risk.hazard.fragility": (
            "FragilityFit HazardConvolution LognormalFragility "
            "annual_failure_frequency fit_lognormal_fragility "
            "power_law_failure_frequency"
        ),
        "uncertis.engineering.risk.lot.common_error": (
            "CommonErrorLotRisks lot_risks_common_error"
        ),
        "uncertis.engineering.risk.lot.correlated": (
            "BoxProbability LotGlobalRisks LotModel lot_global_risks "
            "normal_box_probability"
        ),
        "uncertis.engineering.risk.lot.nonnormal": (
            "NonNormalLotRisks lot_risks_nonnormal"
        ),
        "uncertis.engineering.risk.lot.report": "RequirementReport requirement_report",
        "uncertis.engineering.risk.lot.sequential": (
            "LotInspectionModel LotStoppingOutcome LotStoppingPlan LotStoppingTable "
            "lot_conformance_probability lot_stopping_analysis "
            "lot_stopping_operating_characteristic lot_stopping_table"
        ),
        "uncertis.engineering.risk.measures.consequences": (
            "LOSS_KINDS LossFunction RiskAssessment assess_risk custom_loss "
            "linear_loss piecewise_linear_loss step_loss"
        ),
        "uncertis.engineering.risk.measures.cvar_optimization": (
            "CVaRRepresentation MeanVarianceObjective SmoothedCVaR "
            "VARIANCE_CONVENTIONS combine_scenario_gradients cvar_representation "
            "cvar_ru_derivative_interval cvar_ru_objective mean_variance_objective "
            "smoothed_cvar smoothed_cvar_objective"
        ),
        "uncertis.engineering.risk.measures.dro": (
            "KLWorstCase SimplexProjection TV_CONVENTIONS TotalVariationWorstCase "
            "ZERO_WEIGHT_POLICIES kl_dual_objective project_onto_simplex "
            "worst_case_expectation_kl worst_case_expectation_tv"
        ),
        "uncertis.engineering.risk.measures.loss_measures": (
            "BootstrapInterval MEASURES bootstrap_risk_interval "
            "conditional_value_at_risk exceedance_probability expected_loss "
            "expected_shortfall lognormal_conditional_value_at_risk "
            "lognormal_value_at_risk loss_exceedance_curve "
            "normal_conditional_value_at_risk normal_value_at_risk "
            "poisson_exceedance_probability return_period value_at_risk"
        ),
        "uncertis.engineering.risk.measures.wasserstein_dro": (
            "LIPSCHITZ_NORMS LipschitzWorstCase MAX_WASSERSTEIN_ORDER "
            "WASSERSTEIN_METRICS WassersteinWorstCase ground_distance_matrix "
            "wasserstein_dual_bound worst_case_expectation_wasserstein "
            "worst_case_expectation_wasserstein_lipschitz "
            "worst_case_expectation_wasserstein_points"
        ),
        "uncertis.engineering.risk.regions.bivariate": (
            "ConvexPolygon Ellipse GuardBandedRegion RegionGlobalRisks "
            "RegionSpecificRisk guard_banded_region region_global_risks "
            "region_probability region_specific_risk"
        ),
        "uncertis.engineering.risk.regions.ellipsoid": (
            "Ellipsoid EllipsoidProbability EllipsoidSpecificRisk "
            "ellipsoid_probability ellipsoid_specific_risk"
        ),
        "uncertis.engineering.risk.regions.ellipsoid_global": (
            "EllipsoidGlobalRisks EllipsoidGuardBand ellipsoid_global_risks "
            "ellipsoid_guard_band scale_ellipsoid"
        ),
        "uncertis.engineering.risk.regions.ellipsoid_lot": (
            "EllipsoidLotGuardBand EllipsoidLotRisks LotEllipsoidItem "
            "ellipsoid_lot_guard_band ellipsoid_lot_risks"
        ),
        "uncertis.engineering.risk.regions.polyhedron": (
            "Polyhedron PolyhedronGlobalRisks PolyhedronProbability "
            "PolyhedronSpecificRisk polyhedron_global_risks polyhedron_probability "
            "polyhedron_specific_risk"
        ),
        "uncertis.engineering.risk.regions.polyhedron_guard": (
            "PolyhedronGuardBand PolyhedronSpecificGuardBand inset_polyhedron "
            "polyhedron_guard_band polyhedron_specific_guard_band polyhedron_vertices"
        ),
        "uncertis.engineering.risk.regions.polytope_lot": (
            "PolytopeLotItem PolytopeLotRisks polytope_lot_risks"
        ),
        "uncertis.engineering.risk.regions.polytope_lot_exchangeable": (
            "ExchangeablePolytopeLotRisks polytope_lot_risks_exchangeable"
        ),
        "uncertis.engineering.risk.regions.polytope_lot_shared": (
            "SharedErrorPolytopeLotRisks polytope_lot_risks_shared_error"
        ),
        "uncertis.engineering.risk.regions.retest_stopping": (
            "ReadingErrorLaw RegionRetestRisks SimulatedRegionRetest SimulatedStopping "
            "StoppingAtTrueValue StoppingOutcome laplace_reading_error "
            "normal_reading_error region_retest_risks simulate_region_retest "
            "simulate_stopping_rule stopping_operating_characteristic "
            "stopping_rule_risks student_t_reading_error"
        ),
        "uncertis.engineering.risk.safety.event_tree": (
            "Branch EventSequence EventTree Heading Outcome binary_heading"
        ),
        "uncertis.engineering.risk.safety.fault_tree": (
            "BasicEvent FaultTree GATE_KINDS Gate ImportanceMeasures and_gate "
            "k_of_n_gate or_gate"
        ),
        "uncertis.engineering.risk.safety.fmeca": (
            "CriticalityMatrix FailureMode Fmeca ItemCriticality SEVERITY_CLASSES "
            "risk_priority_number"
        ),
        "uncertis.engineering.risk.safety.fn_curves": (
            "FNCriterion FNCurve FNPoint fn_curve fn_curve_from_event_trees"
        ),
        "uncertis.engineering.risk.safety.hazard_matrix": (
            "MIL_STD_882E_TABLE PROBABILITY_LEVELS RISK_LEVELS SEVERITY_CATEGORIES "
            "hazard_risk_level mil_std_882e_risk_matrix risk_assessment_code"
        ),
        "uncertis.engineering.risk.safety.register": (
            "DiscreteImpact ExposureDistribution ImpactLaw RANKING_KEYS Risk "
            "RiskRegister WaterfallStep register_from_rows"
        ),
        "uncertis.engineering.risk.sequential.bandits": "BanditRun bernoulli_bandit",
        "uncertis.engineering.risk.sequential.best_arm": (
            "HalvingRound SequentialHalvingResult sequential_halving"
        ),
        "uncertis.engineering.risk.sequential.contextual_bandits": (
            "LinUCB LinearBanditRun LinearThompsonSampling simulate_linear_bandit"
        ),
        "uncertis.engineering.risk.sequential.markov_decision": (
            "FiniteHorizonSolution FiniteMDP MDPSolution action_values "
            "backward_induction bellman_residual greedy_policy policy_evaluation "
            "policy_iteration value_iteration"
        ),
        "uncertis.engineering.risk.sequential.off_policy": (
            "LoggedBanditData OffPolicyEstimate direct_method doubly_robust "
            "inverse_propensity_score logged_bandit_data self_normalized_ips"
        ),
    },
    "uncertis.engineering.systems": {
        "uncertis.engineering.systems.adapters": (
            "MarkovComponent SemiMarkovComponent SubsystemComponent"
        ),
        "uncertis.engineering.systems.bdd": (
            "BDD PolynomialMoments ReorderResult VariableEffect"
        ),
        "uncertis.engineering.systems.ccf": (
            "AlphaFactorGroup BetaFactorGroup CCFEvent CCFGroup CommonCauseExpansion "
            "MultipleGreekLetterGroup expand_common_cause normalisation "
            "order_probabilities"
        ),
        "uncertis.engineering.systems.components": (
            "ComponentModel DemandComponent ExponentialComponent FixedProbability "
            "LifeDistributionComponent PeriodicallyTestedComponent RepairableComponent "
            "WeibullComponent"
        ),
        "uncertis.engineering.systems.dynamic": (
            "DFTMonteCarloEstimate DFTStateSpace DynamicBasicEvent DynamicFaultTree "
            "DynamicGate and_gate fdep_gate monte_carlo_unreliability or_gate "
            "pand_gate seq_gate spare_gate vote_gate"
        ),
        "uncertis.engineering.systems.epistemic_ccf": (
            "CCFIntervalBounds EpistemicCCFResult ccf_interval_bounds "
            "ccf_parameter_uncertainty"
        ),
        "uncertis.engineering.systems.importance": (
            "ImportanceMeasures importance_measures structural_importance"
        ),
        "uncertis.engineering.systems.markov": (
            "MarkovReliabilityModel from_states load_sharing_pair "
            "parallel_redundant_pair repairable_k_out_of_n single_repairable_unit "
            "standby_system"
        ),
        "uncertis.engineering.systems.phased": (
            "Phase PhasedMission PhasedMissionResult"
        ),
        "uncertis.engineering.systems.phased_markov": (
            "DiscreteMissionOutcome MarkovPhasedMission MarkovPhasedMissionResult "
            "MissionPhase MissionStage MissionStageModel discrete_mission_outcome"
        ),
        "uncertis.engineering.systems.semi_markov": (
            "SemiMarkovReliabilityModel alternating_renewal_unit"
        ),
        "uncertis.engineering.systems.structure": (
            "Component Expression KOutOfN Parallel ReliabilityBounds "
            "ReliabilityMoments Series SystemStructure bridge compile_expression "
            "expression_components from_fault_tree k_out_of_n parallel series"
        ),
        "uncertis.engineering.systems.system": "MTTFResult SystemModel",
    },
    "uncertis.inverse": {
        "uncertis.inverse.adjoint.adaptive": (
            "AdaptiveAdjointProvider AdaptiveAdjointResult AdaptiveSolution "
            "AdaptiveStepError BOGACKI_SHAMPINE_32 ButcherTableau DORMAND_PRINCE_54 "
            "FrozenAdaptiveGap FrozenMeshGradient GRADIENT_MEANING TrajectoryObjective "
            "adaptive_adjoint_gradient adaptive_integrate frozen_mesh_adjoint "
            "frozen_mesh_objective frozen_vs_adaptive_gap order_condition_residuals "
            "verified_order"
        ),
        "uncertis.inverse.adjoint.ode": (
            "HeatCoefficientModel ODEForwardModel ODESystem ODEWorkCounts "
            "OscillatorBenchmark SimulatorAdapter SimulatorDiagnostics "
            "SimulatorFailure SimulatorFailureError TimeSteppingCounts "
            "damped_oscillator_benchmark damped_oscillator_system "
            "exponential_decay_system heat_coefficient_benchmark"
        ),
        "uncertis.inverse.adjoint.reduced": (
            "DirectionalDerivative ForwardMapFunctional ReducedFunctional "
            "ReducedFunctionalCounts ReducedGradient ResidualModel "
            "Rk4ReducedFunctional SingularStateError StateObjective StateSolveError "
            "StateSolveResult TaylorTestResult affine_residual_model misfit_objective "
            "taylor_test"
        ),
        "uncertis.inverse.benchmarks.aristoff_bangerth": (
            "AristoffBangerthForward BenchmarkChain"
        ),
        "uncertis.inverse.benchmarks.catalog": (
            "BenchmarkCase INVERSE_BENCHMARK_CATALOG InverseBenchmark "
            "correlated_gaussian_benchmark deconvolution_benchmark "
            "diagonal_spectrum_benchmark sparse_sensing_benchmark"
        ),
        "uncertis.inverse.benchmarks.cosmology": (
            "BaoDegeneracyReport BaoDistanceModel CalibrationNoise "
            "CorrelatedExpansionBenchmark ExpansionHistoryModel GreedyDesign "
            "IntervalCalibration JointExpansionModel WhitenedSpectrum "
            "bao_degeneracy_report correlated_calibration_benchmark "
            "greedy_redshift_design interval_calibration linear_gaussian_eig "
            "synthetic_expansion_history_benchmark whitened_spectrum"
        ),
        "uncertis.inverse.benchmarks.count_functional": (
            "CATALOG_BENCHMARK_CASES COVERAGE_SEEDS_FULL COVERAGE_SEEDS_QUICK "
            "CoverageStudy DiscrepancyBenchmark FunctionalAnalysis FunctionalBenchmark "
            "FunctionalTradeoff GaussianConditionalReference PoissonBenchmark "
            "PoissonEMResult PoissonReference PoissonScalarReference "
            "discrepancy_benchmark discrepancy_coverage_study fredholm_kernel "
            "functional_analysis functional_benchmark functional_truth_profile "
            "gaussian_conditional_reference poisson_em poisson_image_benchmark "
            "poisson_scalar_benchmark poisson_scalar_reference zero_count_upper_limit"
        ),
        "uncertis.inverse.benchmarks.gravity": (
            "GRAVITY_BENCHMARK_CATALOG GravityBenchmark GravitySpectrum centroid_depth "
            "depth_weighted_tikhonov depth_weights distinguishability "
            "gravity_inversion_benchmark gravity_kernel_matrix gravity_spectrum "
            "null_space_element prism_attraction sensitivity_depth_exponent "
            "single_layer_fit"
        ),
        "uncertis.inverse.benchmarks.gravity_sphere": (
            "DegreeResolution GravityDesign GravityPosterior GravitySphereBenchmark "
            "ResolutionSweepRow degree_resolution degree_signal_variance "
            "gravity_design gravity_posterior gravity_sphere_benchmark kaula_prior_sd "
            "legendre_orthonormality_error normalized_legendre_table omission_variance "
            "point_mass_coefficients point_mass_radial_gravity resolution_sweep "
            "resolved_degree sphere_design"
        ),
        "uncertis.inverse.benchmarks.imaging_pde": (
            "EXTENDED_BENCHMARK_CATALOG GaussianBlur2DOperator NonlinearBenchmark "
            "RayTransformOperator elliptic_benchmark exponential_decay_benchmark "
            "heat_initial_condition_benchmark image_deblur_benchmark "
            "masked_tomography_benchmark parallel_beam_rays ray_pixel_intersections "
            "squared_map_benchmark"
        ),
        "uncertis.inverse.benchmarks.inference_comparison": (
            "EvidenceRow ExpansionData ExpansionInferenceProblem InferenceComparison "
            "LaplaceFit MethodSummary ModelComparison ModelSpec PriorSensitivityRow "
            "build_problem compare_inference_methods compare_models evidence_category "
            "laplace_fit model_spec offset_marginal_covariance "
            "offset_marginal_log_likelihood prior_width_sensitivity "
            "synthetic_expansion_data"
        ),
        "uncertis.inverse.benchmarks.orbit": (
            "BiasIdentifiability CorrelationCalibration TwoBodyRangeModel "
            "correlation_calibration_study orbit_determination_benchmark "
            "range_noise_covariance station_bias_identifiability"
        ),
        "uncertis.inverse.ensemble.consensus": (
            "ConsensusSamplingResult consensus_based_sampling"
        ),
        "uncertis.inverse.ensemble.kalman": (
            "EnsembleInversionResult ensemble_kalman_inversion ensemble_smoother_mda"
        ),
        "uncertis.inverse.ensemble.langevin": (
            "InteractingLangevinResult interacting_langevin_sampler"
        ),
        "uncertis.inverse.ensemble.localization": (
            "ETPFResult InflatedEnsemble InflationReport LocalizedUpdate "
            "SquareMapReference adaptive_inflation ensemble_transform_particle_filter "
            "estimate_inflation gaspari_cohn_taper localized_ensemble_kalman_update "
            "square_map_reference"
        ),
        "uncertis.inverse.ensemble.regularized_eki": (
            "EnsembleKalmanUpdate TikhonovEnsembleResult ensemble_kalman_update "
            "tikhonov_ensemble_kalman_inversion"
        ),
        "uncertis.inverse.ensemble.unscented": (
            "UnscentedInversionResult unscented_kalman_inversion"
        ),
        "uncertis.inverse.forward.elliptic": (
            "AdjointGradient EllipticDiffusion1D FluxBalance PDESolveCounts "
            "TridiagonalFactorization adjoint_gradient solve_tridiagonal "
            "solve_tridiagonal_transpose"
        ),
        "uncertis.inverse.forward.elliptic_2d": (
            "EllipticDiffusion2D ExplicitStability FineGridData FluxBalance2D "
            "HeatExplicitEuler1D LinearSolveRecord LinearSolverError "
            "UnstableTimeStepError explicit_amplification_factors "
            "explicit_heat_inverse_problem explicit_mode_growth explicit_stability "
            "explicit_stability_limit synthetic_fine_grid_data"
        ),
        "uncertis.inverse.forward.heat": (
            "HeatEquation1D HeatSolveCounts HeatSource1D heat_amplification "
            "heat_semigroup_singular_values"
        ),
        "uncertis.inverse.forward.laws": (
            "BinomialLaw CensoredGaussianLaw GaussianLaw LikelihoodIteration "
            "MaximumLikelihoodResult MissingMask ObservationLaw PoissonLaw StudentTLaw "
            "maximum_likelihood_linear"
        ),
        "uncertis.inverse.forward.non_gaussian_laws": (
            "GaussianMixtureOutlierLaw HeteroscedasticGaussianLaw HuberLaw "
            "IntervalCensoredGaussianLaw MarginalScaleGaussianLaw "
            "MultivariateStudentTLaw NegativeBinomialLaw ProfiledScaleGaussianLaw "
            "StateDependentCovarianceLaw huber_sandwich_covariance"
        ),
        "uncertis.inverse.forward.observation": (
            "ForwardResponse GaussianObservationModel ParameterVector"
        ),
        "uncertis.inverse.function_space.matrix_free": (
            "KernelProbe MatrixFreeLIS MatrixFreeResolution ResolutionProbe "
            "SolveRecord jvp_vjp_operator matrix_free_lis probe_resolution "
            "subspace_angles"
        ),
        "uncertis.inverse.function_space.representation": (
            "CredibleBands HatBasis PiecewiseConstantBasis SineBasis "
            "SpectralGaussianPrior credible_bands"
        ),
        "uncertis.inverse.function_space.subspaces": (
            "AveragingKernel BoundaryEffect CosineBasis LISProjectedPosterior "
            "LISProjectionError LikelihoodInformedSubspace ResolutionOperator "
            "ShiftedLegendreBasis WhittleMaternPrior1D averaging_kernel "
            "cosine_spectral_prior likelihood_informed_subspace lis_linear_posterior "
            "lis_projection_error local_average_functional matern_covariance "
            "nonlinear_lis point_functional resolution_kernel_surface "
            "resolution_operator"
        ),
        "uncertis.inverse.gaussian.goal_oriented": (
            "GaussNewtonOperator GoalPosteriorResult goal_posterior_covariance"
        ),
        "uncertis.inverse.gaussian.laplace": (
            "ImportanceCorrection LowRankLaplacePosterior PosteriorCovarianceAction "
            "SpectralInformationGain laplace_importance_correction "
            "low_rank_laplace_posterior posterior_covariance_action"
        ),
        "uncertis.inverse.gaussian.linear": (
            "GaussianLinearPosterior LowRankGaussianPosterior PredictiveDistribution "
            "PriorWhitenedInformation linear_gaussian_posterior low_rank_posterior "
            "prior_whitened_information"
        ),
        "uncertis.inverse.gaussian.qoi_covariance": (
            "QoICovariance QoILowRankCovariance qoi_low_rank_covariance "
            "qoi_posterior_covariance"
        ),
        "uncertis.inverse.identification.heat_flux": (
            "BeckEstimate EnergyBalance EqualNoiseResolution FluxEstimate "
            "FluxPosterior KernelResolution SensitivityRow SlabFluxOperator "
            "SlabProperties SyntheticIHCPData bayesian_flux_posterior beck_linear_map "
            "beck_noise_gain beck_sequential_estimate cgls_flux_estimate "
            "impulse_response_peak_time insulated_slab_flux_response kernel_resolution "
            "resolution_at_noise_level select_gp_hyperparameters "
            "semi_infinite_flux_response sensitivity_summary step_pulse "
            "synthetic_ablator_slab synthetic_ihcp_data tikhonov_flux_estimate "
            "triangular_pulse"
        ),
        "uncertis.inverse.identification.inertia": (
            "ExcitationAssessment InertiaData InertiaLaplace InertiaPosterior "
            "InertiaProblem PrincipalAxes RealizabilityCheck RegressionEstimate "
            "assess_excitation check_realizable excitation_torques inertia_entries "
            "inertia_from_theta inertia_laplace principal_axes regression_estimate "
            "simulate_inertia_data theta_from_inertia"
        ),
        "uncertis.inverse.identification.linear_calibration": (
            "IdentifiabilityDiagnostic LinearCalibrationResult PredictionTarget "
            "calibrate_linear_gaussian diagnose_linear_identifiability"
        ),
        "uncertis.inverse.identification.modal": (
            "DamageClassSelection ModalData ModalLaplace ModalSolution ModalStructure "
            "ModalTMCMC ModalUpdatingProblem ModeMatch damage_class_selection "
            "match_modes modal_laplace modal_tmcmc simulate_modal_data"
        ),
        "uncertis.inverse.identification.profile": (
            "EstimabilityResult ProfileInterval ProfileLikelihoodResult ProfilePoint "
            "delta_method_variance efficient_information functional_estimability "
            "profile_interval profile_likelihood"
        ),
        "uncertis.inverse.identification.profile_2d": (
            "BootstrapCalibrationResult ODESensitivityResult Profile2DPoint "
            "Profile2DResult ProfileRegion2D bootstrap_lr_calibration ode_sensitivity "
            "profile_likelihood_2d profile_region_2d"
        ),
        "uncertis.inverse.identification.thermal_network": (
            "PredictiveBand SensorResponse SteadyState SteadyTest "
            "ThermalCorrelationProblem ThermalLaplace ThermalLink ThermalModel "
            "ThermalNetwork ThermalParameter ThermalPosterior ThermalSolveError "
            "TransientResponse TransientTest check_thermal_jacobian "
            "demo_calibration_tests demo_flight_case demo_spacecraft_model "
            "demo_transient_test identifiability_report predict_flight "
            "profile_log_parameter simulate_thermal_data simulate_transient "
            "solve_steady_state thermal_laplace thermal_tmcmc"
        ),
        "uncertis.inverse.linear.flexible_hybrid": (
            "FlexibleHybridResult flexible_hybrid_lsqr"
        ),
        "uncertis.inverse.linear.ill_posed": (
            "DiscreteIllPosedProblem backward_heat_problem second_derivative_problem"
        ),
        "uncertis.inverse.linear.iterative": (
            "IterativeRegularizationResult expected_noise_norm hybrid_lsqr "
            "krylov_regularization landweber"
        ),
        "uncertis.inverse.linear.parameter_selection": (
            "CrossValidationPath RegularizationPath RegularizationSelection "
            "SelectionStudy SelectionStudyRow SelectionStudySummary "
            "grouped_cross_validation logarithmic_grid regularization_path "
            "select_regularization selection_rule_study"
        ),
        "uncertis.inverse.linear.problem": (
            "ConstrainedSolution LinearEstimatorAnalysis LinearInverseProblem "
            "LinearInverseSolution RegularizedFactorization TotalLeastSquaresSolution "
            "bounded_least_squares equality_constrained_least_squares "
            "linear_estimator_analysis nonnegative_least_squares "
            "regularized_factorization solve_regularized total_least_squares"
        ),
        "uncertis.inverse.linear.proximal": (
            "L1Result TotalVariationResult frobenius_norm_bound "
            "l1_regularized_least_squares lasso_zero_threshold "
            "total_variation_regularized_least_squares total_variation_value"
        ),
        "uncertis.inverse.linear.regularization": (
            "NonlinearTikhonovResult PicardCoefficients RegularizationParameterChoice "
            "TikhonovSolution TruncatedSVDSolution discrepancy_principle "
            "generalized_cross_validation l_curve nonlinear_tikhonov "
            "picard_coefficients tikhonov truncated_svd"
        ),
        "uncertis.inverse.linear.sparse_penalties": (
            "HuberTVResult IRLSResult NonconvexResult TGV2DResult TGVResult "
            "huber_total_variation_least_squares huber_total_variation_value "
            "irls_regularized_least_squares mcp_penalty nonconvex_sparse_least_squares "
            "prox_mcp prox_scad scad_penalty tgv2_least_squares_1d "
            "tgv2_least_squares_2d"
        ),
        "uncertis.inverse.linear.spectral": (
            "GeneralizedSVD SpectralDiagnostics generalized_svd gsvd_tikhonov "
            "spectral_diagnostics"
        ),
        "uncertis.inverse.nonlinear.approximation_error": (
            "ApproximationErrorModel estimate_approximation_error"
        ),
        "uncertis.inverse.nonlinear.calibration": (
            "CALIBRATION_GRADIENTS CalibrationPosterior CalibrationProblem Experiment "
            "FisherIdentifiability LeastSquaresCalibration NoiseModel "
            "fisher_identifiability"
        ),
        "uncertis.inverse.nonlinear.constrained": (
            "BoundedGaussNewtonIteration BoundedGaussNewtonResult ReducedSystem "
            "RobustGaussNewtonIteration RobustGaussNewtonResult "
            "VariableProjectionIteration VariableProjectionResult bounded_gauss_newton "
            "robust_gauss_newton robust_loss robust_weight variable_projection "
            "variable_projection_reduced_system"
        ),
        "uncertis.inverse.nonlinear.discrepancy": (
            "DISCREPANCY_KERNELS DiscrepancyCalibration DiscrepancyFit "
            "DiscrepancyIdentifiability DiscrepancyPosterior DiscrepancyPrediction "
            "DiscrepancyProcess KnownNoise LogLinearNoise discrepancy_kernel"
        ),
        "uncertis.inverse.nonlinear.error_correlation": (
            "ERROR_CORRELATION_KERNELS ErrorCorrelation error_correlation_kernel"
        ),
        "uncertis.inverse.nonlinear.gauss_newton": (
            "CallbackForward DerivativeCheck DifferentiableForward "
            "GaussNewtonIteration GaussNewtonResult IRGNMIteration IRGNMResult "
            "ModelCounts check_derivatives gauss_newton_krylov "
            "iteratively_regularized_gauss_newton"
        ),
        "uncertis.inverse.nonlinear.multifidelity": (
            "ActiveSurrogateResult ApproximationErrorCostReport CostModel CostReport "
            "ExtrapolationReport GridPosteriorError MultilevelLevelResult "
            "MultilevelMCMCResult PredictiveSurrogate RefinementStep "
            "SensitivityErrorReport WarmStartLevel WarmStartResult "
            "active_surrogate_posterior approximation_error_cost "
            "coarse_to_fine_warm_start cost_normalised_ess declare_cost_model "
            "delayed_acceptance_cost extrapolation_report fine_equivalent_cost "
            "grid_posterior_error measure_cost_model multilevel_mcmc "
            "multilevel_sample_allocation surrogate_mean_forward "
            "validate_sensitivities"
        ),
        "uncertis.inverse.nonlinear.prediction": (
            "PosteriorPrediction PredictedQuantity predict"
        ),
        "uncertis.inverse.nonlinear.trust_region": (
            "NewtonTrustRegionCounts NewtonTrustRegionResult "
            "newton_trust_region_inversion"
        ),
        "uncertis.inverse.pose_graphs.certified": (
            "RelativePose SynchronizedPoses synchronize"
        ),
        "uncertis.inverse.pose_graphs.least_squares": (
            "AdjustedPoses GroupLink adjust_poses"
        ),
        "uncertis.inverse.sampling.laplace": (
            "ChainResult EvaluationCounts LaplaceApproximation MapEstimate "
            "MarginalVariances NonlinearBayesProblem RMLResult RTOResult compute_map "
            "dili_chain gpcn_chain laplace_approximation pcn_chain "
            "randomize_then_optimize randomized_maximum_likelihood sample_moments"
        ),
        "uncertis.inverse.sampling.local_approximation": (
            "LocalApproximationChainResult LocalDelayedAcceptanceResult LocalFit "
            "RefinementEvent local_approximation_delayed_acceptance "
            "local_approximation_metropolis local_weighted_fit"
        ),
        "uncertis.inverse.sampling.reference_samplers": (
            "DimensionStudy DimensionStudyRow QuadratureReference ReferenceComparison "
            "RegionReport SMCRepeatSummary TemperedSMCPosterior banana_target "
            "chain_region_fractions compare_to_reference pcn_dimension_study "
            "quadrature_reference reference_for_target repeat_tempered_smc "
            "square_bimodal_target tempered_smc_from_target tempered_smc_posterior"
        ),
        "uncertis.inverse.sampling.sbi": (
            "ABCOutcome BimodalComparison BimodalConfig DiffusionConvergence "
            "DiffusionSamplingResult GaussianScoreProblem GridDensity "
            "LinearGaussianCase LinearGaussianDiffusionProblem MethodReport "
            "NoisyScoreComparison OODSummary PREDECLARED_SEEDS PlugAndPlayResult "
            "ProposalTrainingRefused SimulationDataset SimulationFailure "
            "SimulationSplits SimulatorContract SummaryOODDetector "
            "SyntheticLikelihoodGrid SyntheticLikelihoodResult ToleranceRow "
            "ToleranceStudy TrainedModel VPSchedule WorkLedger abc_tolerance_study "
            "bimodal_contract bimodal_exact_posterior check_training_policy "
            "crps_ensemble_value diffusion_convergence_study "
            "diffusion_posterior_sampling draw_dataset fit_summary_ood_detector "
            "gaussian_proximal_denoiser linear_gaussian_case linear_gaussian_contract "
            "make_splits noisy_score_comparison plug_and_play_proximal_gradient "
            "posterior_score_t0 run_abc_rejection run_abc_smc run_bimodal_comparison "
            "simulate_summary slow_bimodal_config synthetic_likelihood_grid "
            "synthetic_log_likelihood train_flow_matching train_npe train_nre"
        ),
        "uncertis.inverse.sampling.targets": (
            "LinearGaussianSBCResult SBC_CAVEAT TargetCounts "
            "WhitenedGaussianPriorTarget physical_posterior sample_hmc sample_pcn "
            "simulation_based_calibration_linear_gaussian"
        ),
        "uncertis.inverse.sampling.tensor_posterior": (
            "ProposalChain TensorPosterior WeightedSample tensor_posterior"
        ),
        "uncertis.inverse.sampling.transport_maps": (
            "DensityTransportFit SVGDPosteriorResult SampleTransportFit "
            "TriangularTransportMap compare_samples_to_reference "
            "fit_triangular_map_from_density fit_triangular_map_from_samples "
            "svgd_posterior"
        ),
    },
    "uncertis.inverse.assimilation": {
        "uncertis.inverse.assimilation.enkf": (
            "AdditiveGaussianModel Ensemble EnsembleAnalysis ensemble_analysis "
            "ensemble_forecast inflate initial_ensemble"
        ),
        "uncertis.inverse.assimilation.ensemble_filter": (
            "ANALYSIS_METHODS EnsembleKalmanResult ensemble_kalman_filter"
        ),
        "uncertis.inverse.assimilation.fourdvar": (
            "FourDimensionalVariationalCost FourDimensionalVariationalResult "
            "VARIATIONAL_FORMULATIONS VARIATIONAL_GRADIENTS "
            "four_dimensional_variational four_dimensional_variational_cost "
            "incremental_four_dimensional_variational "
            "weak_constraint_four_dimensional_variational"
        ),
        "uncertis.inverse.assimilation.localization": (
            "Localization gaspari_cohn letkf_analysis localization_matrix "
            "localized_ensemble_analysis"
        ),
        "uncertis.inverse.assimilation.relaxation": (
            "RELAXATION_METHODS Relaxation relax_to_prior_perturbations "
            "relax_to_prior_spread"
        ),
        "uncertis.inverse.assimilation.smoother": (
            "EnsembleSmootherResult ensemble_kalman_smoother"
        ),
        "uncertis.inverse.assimilation.square_root": (
            "EnsembleTransformAnalysis eakf_analysis etkf_analysis"
        ),
        "uncertis.inverse.assimilation.variational": (
            "VariationalAnalysis three_dimensional_variational"
        ),
    },
    "uncertis.inverse.filtering": {
        "uncertis.inverse.filtering.benchmark_models": (
            "LORENZ63_STEP LORENZ96_STEP lorenz63 lorenz63_rhs lorenz96 lorenz96_rhs"
        ),
        "uncertis.inverse.filtering.consistency": (
            "CovarianceRealismResult NeesResult NisResult WhitenessResult "
            "covariance_realism innovation_whiteness_test nees nees_from_filter "
            "nees_series nees_test nees_test_from_filters nis_series nis_test "
            "nis_test_from_filter"
        ),
        "uncertis.inverse.filtering.extended": (
            "UnscentedTransformResult UnscentedWeights extended_kalman_filter "
            "unscented_kalman_filter unscented_transform unscented_update"
        ),
        "uncertis.inverse.filtering.extended_score": (
            "ExtendedKalmanObjective ExtendedKalmanScoreResult"
        ),
        "uncertis.inverse.filtering.gaussian_mixture": (
            "GaussianMixturePropagation GaussianMixtureState UnivariateSplitting "
            "nonlinearity_index propagate_gaussian_mixture "
            "propagate_gaussian_mixture_procedure split_gaussian univariate_splitting"
        ),
        "uncertis.inverse.filtering.inertial": (
            "INERTIAL_STATE InertialIncrement inertial_model inertial_step"
        ),
        "uncertis.inverse.filtering.kalman": (
            "GaussianState KalmanConditioningWarning KalmanFilterResult "
            "MeasurementUpdate SmootherResult SteadyStateKalman "
            "gain_from_cross_covariance gaussian_log_density kalman_filter "
            "kalman_predict kalman_update linear_gaussian_update rts_smoother "
            "steady_state_kalman"
        ),
        "uncertis.inverse.filtering.on_groups": (
            "GroupFilterResult GroupModel GroupSensor group_kalman_filter "
            "group_particle_filter group_smoother group_unscented_filter"
        ),
        "uncertis.inverse.filtering.parameter_estimation": (
            "EMResult StateSpaceFit fit_state_space_mle linear_gaussian_em "
            "particle_marginal_metropolis_hastings smoothed_lag_one_covariances"
        ),
        "uncertis.inverse.filtering.particle": (
            "ParticleDegeneracyWarning ParticleFilterResult bootstrap_particle_filter "
            "effective_sample_size systematic_resample"
        ),
        "uncertis.inverse.filtering.particle_proposals": (
            "auxiliary_particle_filter optimal_proposal_particle_filter"
        ),
        "uncertis.inverse.filtering.particle_smoothing": (
            "ParticleSmootherResult ffbs_particle_smoother"
        ),
        "uncertis.inverse.filtering.remainder_robust": (
            "RemainderRobustGain RemainderRobustUpdate gaussian_remainder_bound "
            "remainder_robust_gain remainder_robust_update"
        ),
        "uncertis.inverse.filtering.state_space": (
            "LinearGaussianStateSpace NonlinearStateSpace StateSpaceModel "
            "StateSpaceSimulation simulate"
        ),
        "uncertis.inverse.filtering.state_space_dual_derivatives": (
            "dual_matrix_derivatives dual_vector_derivatives"
        ),
        "uncertis.inverse.filtering.state_space_information": (
            "StateSpaceDesign StateSpaceParameterModel rank_state_space_designs "
            "sampling_schedules"
        ),
        "uncertis.inverse.filtering.state_space_observation_information": (
            "ModelDerivatives PerStep StateSpaceObservationModel"
        ),
    },
    "uncertis.inverse.pose_graphs": {
        "uncertis.inverse.pose_graphs.certified": (
            "RelativePose SynchronizedPoses synchronize"
        ),
        "uncertis.inverse.pose_graphs.least_squares": (
            "AdjustedPoses GroupLink adjust_poses"
        ),
    },
    "uncertis.measurement": {
        "uncertis.measurement.calibration.calibration": (
            "InversePrediction StraightLineFit deming_line deming_slope "
            "inverse_prediction ols_line york_line"
        ),
        "uncertis.measurement.calibration.calibration_bayes": (
            "BayesianInversePrediction CalibrationCoverageStudy DarkUncertaintyFit "
            "DarkUncertaintyPosterior EstimatorErrorRow EstimatorErrorStudy "
            "InverseEstimatorComparison InversePrior StructuralLineFit "
            "bayesian_inverse_prediction calibration_coverage_study "
            "compare_inverse_estimators dark_uncertainty_fit "
            "dark_uncertainty_posterior dark_uncertainty_prior_sensitivity "
            "estimator_error_study structural_line_fit"
        ),
        "uncertis.measurement.calibration.calibration_eiv": (
            "CalibratedResponseStage ChainCalibration JointInversePrediction "
            "MultichannelCalibrationFit OrthogonalDistanceFit RegressionModel "
            "calibrate_chain_response joint_inverse_prediction "
            "multichannel_inverse_prediction multichannel_line_fit "
            "orthogonal_distance_regression polynomial_model"
        ),
        "uncertis.measurement.calibration.calibration_eiv_variances": (
            "BayesianEivReplicatePosterior EivReplicateCoverageStudy EivReplicateState "
            "EivVariancePrior SharedReferenceConsensus SharedReferenceStudy "
            "UncertainReferenceFit UncertainReferenceStudy "
            "bayesian_eiv_line_replicates consensus_with_shared_reference "
            "eiv_replicate_coverage_study eiv_replicate_full_conditional "
            "eiv_replicate_log_joint shared_reference_study uncertain_reference_line "
            "uncertain_reference_log_likelihood uncertain_reference_study"
        ),
        "uncertis.measurement.calibration.calibration_functional_prior": (
            "FunctionalCalibrationPosterior FunctionalInversePrediction "
            "FunctionalPriorStudy functional_calibration_posterior "
            "functional_prior_study"
        ),
        "uncertis.measurement.calibration.calibration_functional_scales": (
            "FunctionalScaleFit FunctionalScaleStudy ScalePlugInInverse "
            "estimate_functional_scales functional_inverse_with_estimated_scales "
            "functional_log_marginal_gradient functional_log_marginal_likelihood "
            "functional_scale_study"
        ),
        "uncertis.measurement.calibration.calibration_gain_cubic": (
            "CubicGainFit CubicGainInverse cube_terms cubic_gain_fit "
            "cubic_gain_inverse_prediction full_cubic_terms"
        ),
        "uncertis.measurement.calibration.calibration_gain_eiv": (
            "EivGainCoverageStudy EivGainFit eiv_gain_coverage_study "
            "eiv_gain_expected_information eiv_gain_fit eiv_gain_gradient "
            "eiv_gain_inverse_prediction eiv_gain_negative_log_likelihood "
            "eiv_gain_observed_information"
        ),
        "uncertis.measurement.calibration.calibration_gain_quadratic": (
            "JointEivCoverageStudy JointEivGainFit QuadraticGainCoverageStudy "
            "QuadraticGainFit QuadraticGainInverse full_quadratic_terms "
            "joint_eiv_coverage_study joint_eiv_expected_information "
            "joint_eiv_gain_fit joint_eiv_gradient joint_eiv_inverse_prediction "
            "joint_eiv_negative_log_likelihood joint_eiv_observed_information "
            "joint_reference_covariance quadratic_gain_coverage_study "
            "quadratic_gain_fit quadratic_gain_inverse_prediction square_terms"
        ),
        "uncertis.measurement.calibration.calibration_gain_readings": (
            "PerStandardCoverageStudy PerStandardGainFit ReplicateGainCoverageStudy "
            "ReplicateGainFit ReplicateGainInverse per_standard_coverage_study "
            "per_standard_gain_fit replicate_gain_coverage_study replicate_gain_fit "
            "replicate_gain_inverse_prediction replicate_gain_log_likelihood"
        ),
        "uncertis.measurement.calibration.calibration_matrix_gain": (
            "MatrixGainCoverageStudy MatrixGainFit MatrixGainInverse "
            "matrix_gain_coverage_study matrix_gain_fit matrix_gain_inverse_prediction"
        ),
        "uncertis.measurement.calibration.calibration_models": (
            "BootstrapSummary CalibrationInversionError ClosedCurveArea "
            "CoefficientTest ExactRatioBootstrap GuentherPossoloFit "
            "GuentherPossoloMonteCarlo InformationCriteria LogisticRatioFit "
            "NestedFTest OriginLineFit PoissonGoodnessOfFit PoissonJeffreysPosterior "
            "PolynomialInversion ProfileRatioSet ProportionalEIVFit ScalarPosterior "
            "SlopeMonteCarlo bootstrap_pairs boxplot_rule chi_square_from_rmsr "
            "fourier_curve_area guenther_possolo_fit guenther_possolo_monte_carlo "
            "information_criteria invert_polynomial_in_range logistic_ratio_fit "
            "origin_line_fit origin_line_posterior poisson_goodness_of_fit "
            "poisson_jeffreys_posterior polygon_area polynomial_coefficient_tests "
            "polynomial_degree_tests proportional_eiv_fit proportional_eiv_monte_carlo "
            "real_polynomial_roots"
        ),
        "uncertis.measurement.calibration.calibration_nonlinear": (
            "CalibrationInterval CorrelatedStandardsFit CorrelatedStandardsStudy "
            "LineCalibrationDesign NonlinearCalibrationFit NonlinearInversePrediction "
            "ResponseModel calibration_inverse_interval correlated_standards_study "
            "design_variance_factor exponential_response four_parameter_logistic "
            "gls_line line_calibration_design nonlinear_calibration_fit "
            "nonlinear_inverse_prediction"
        ),
        "uncertis.measurement.calibration.calibration_separate_bootstrap": (
            "SeparateBootstrapCoverageStudy SeparateCovarianceBootstrap "
            "separate_bootstrap_coverage_study separate_covariance_bootstrap"
        ),
        "uncertis.measurement.calibration.calibration_separate_covariance": (
            "EqualCovarianceTest SeparateCovarianceCoverageStudy SeparateCovarianceFit "
            "equal_covariance_test separate_covariance_coverage_study "
            "separate_covariance_fit separate_gain_inverse_prediction"
        ),
        "uncertis.measurement.calibration.calibration_structural": (
            "BayesianEivPosterior ConditionalLaw EivCoverageStudy EivPrior EivState "
            "IntervalMethodRow PosteriorSummary StructuralBootstrap StructuralSeStudy "
            "StructuralStandardErrors bayesian_eiv_coverage_study bayesian_eiv_line "
            "effective_sample_size eiv_full_conditional eiv_log_joint "
            "structural_bootstrap structural_se_study structural_standard_errors"
        ),
        "uncertis.measurement.calibration.dark_uncertainty_tests": (
            "BoundaryNullStudy DarkUncertaintyTest boundary_lr_critical_value "
            "boundary_lr_null_study boundary_lr_p_value "
            "consensus_with_reference_uncertainty dark_uncertainty_lr_test "
            "effective_uncertainties line_dark_uncertainty_p_value"
        ),
        "uncertis.measurement.calibration.detection": (
            "FiellerSet NormalDetectionLimits PoissonCriticalCount fieller_set "
            "normal_detection_limits poisson_critical_count"
        ),
        "uncertis.measurement.calibration.holdout": (
            "HoldoutCheck HoldoutSplit holdout_check split_holdout"
        ),
        "uncertis.measurement.calibration.polynomial": (
            "CalibrationPrediction PolynomialCalibration polynomial_calibration"
        ),
        "uncertis.measurement.comparison.agreement": (
            "BlandAltman bland_altman concordance_correlation pearson_correlation"
        ),
        "uncertis.measurement.comparison.consensus_correlated": (
            "CorrelatedConsensus correlated_consensus group_effect_covariance"
        ),
        "uncertis.measurement.comparison.consensus_group_reml": (
            "GroupCorrelationFit fit_group_correlation_consensus "
            "group_restricted_loglikelihood"
        ),
        "uncertis.measurement.comparison.meta_heterogeneity": (
            "HeterogeneityInterval PermutationTest Tau2Estimate heterogeneity_interval "
            "moderator_permutation_test random_effects_log_likelihood "
            "sign_permutation_test tau2_boundary_lr tau2_estimate tau2_estimates"
        ),
        "uncertis.measurement.comparison.meta_heterogeneity_eb": (
            "HsEbEstimate ProfileLikelihoodInterval tau2_hs_eb "
            "tau2_profile_likelihood_interval"
        ),
        "uncertis.measurement.comparison.meta_multilevel": (
            "MultivariateMeta ThreeLevelFit multivariate_between_moment "
            "multivariate_gls multivariate_log_likelihood multivariate_meta "
            "three_level_fit three_level_gls three_level_log_likelihood "
            "three_level_score"
        ),
        "uncertis.measurement.comparison.meta_regression": (
            "MetaPrediction MetaRegression log_risk_ratio_effects meta_regression"
        ),
        "uncertis.measurement.comparison.noninferiority": (
            "DifferenceInterval ExactScoreResult ScoreDifferenceTest "
            "difference_interval exact_likelihood_score_test restricted_proportions "
            "score_difference_test"
        ),
        "uncertis.measurement.comparison.noninferiority_ratio": (
            "RatioNoninferiorityTest RatioSizeResult ratio_noninferiority_test "
            "ratio_test_size restricted_ratio_proportions"
        ),
        "uncertis.measurement.comparison.proficiency": (
            "AlgorithmAResult ConcordanceInterval GwetAc1 McDonaldOmega "
            "PerformanceScore RepeatedBlandAltman classify_score concordance_interval "
            "gwet_ac1 mcdonald_omega repeated_bland_altman robust_algorithm_a "
            "z_prime_score z_score zeta_score"
        ),
        "uncertis.measurement.comparison.proficiency_correlated": (
            "JointConsensus JointScore JointScoreStudy JointScores joint_consensus "
            "joint_score_study joint_scores shared_standard_covariance "
            "stated_covariance"
        ),
        "uncertis.measurement.comparison.quantitative_structure": (
            "AdditiveFit AdditivityAssessment AxiomCount ConjointReport "
            "INTERVAL_STRUCTURE_STATEMENT IndependenceReport MonotonicityReport "
            "NullViolations additive_fit assess_additivity conjoint_report "
            "double_cancellation_count independence_count monotonicity_count "
            "simulate_additive_violations thomsen_count"
        ),
        "uncertis.measurement.comparison.ratio_interval": (
            "RatioConfidenceInterval RatioCoverage ratio_interval_coverage "
            "ratio_score_interval ratio_score_statistic"
        ),
        "uncertis.measurement.comparison.reliability": (
            "CohenKappa ConstrainedCountUncertainty DStudy FleissKappa "
            "GeneralizabilityStudy IccEstimate IntraclassCorrelations "
            "KrippendorffAlpha cohen_kappa constrained_count_uncertainty "
            "cronbach_alpha fleiss_kappa generalizability_study "
            "intraclass_correlations krippendorff_alpha spearman_brown "
            "standard_error_of_measurement"
        ),
        "uncertis.measurement.data.dataset_csv": (
            "CsvFormat DuplicateGroup IngestRow IngestTable InvalidCell "
            "read_dataset_csv"
        ),
        "uncertis.measurement.data.dataset_jsonl": (
            "JsonlFormat jsonl_cell_rows read_dataset_jsonl"
        ),
        "uncertis.measurement.data.dataset_manifest": (
            "COLUMN_DTYPES ColumnSpec DATASET_LABELS DatasetManifest "
            "MANIFEST_SCHEMA_VERSION MISSING_POLICIES ManifestVerificationError "
            "RawFile SchemaDriftError SourceInfo SplitDeclaration TransformationStep "
            "VerificationReport derived_cache_key sha256_file"
        ),
        "uncertis.measurement.data.dataset_splits": (
            "assign_rows plan_unit_split table_units verify_split_plan"
        ),
        "uncertis.measurement.data.dataset_table": (
            "DatasetFormatError PARSER_CSV PARSER_JSONL PARSER_TSV "
            "declared_text_format format_kind indication_csv_text read_dataset_table "
            "text_format_from_dict"
        ),
        "uncertis.measurement.data.datasets": (
            "ChannelSpec CovarianceSidecar DATASET_SCHEMA_VERSION MeasurementDataset"
        ),
        "uncertis.measurement.data.interpretation": (
            "BandCoverage DifferenceSignificance EquivalenceSummary GaussianUpdate "
            "LeastSquaresFit OddsRatioShrinkage SimexFit SimultaneousBand "
            "attenuated_slope difference_significance equivalence_from_summary "
            "gaussian_update isotope_atomic_weight isotope_atomic_weight_uncertainty "
            "joint_coverage least_squares_fit log_relative_error pointwise_constant "
            "prior_from_reduction_range reliability_ratio sceptical_odds_ratio "
            "simex_extrapolate simex_sensitivity simex_slope simultaneous_constant"
        ),
        "uncertis.measurement.data.interpretation_reports": (
            "InterpretationRecord ScientificObjective interpretation_from_equivalence "
            "interpretation_from_noninferiority interpretation_report"
        ),
        "uncertis.measurement.data.laboratories": (
            "HeaterStepResponse PixelMeanUncertainty TiltUncertainty TwoDofChain "
            "TwoDofModes WeibullStrengthSummary heater_step_response lag_peak "
            "node_energy_balance pixel_covariance pixel_mean_uncertainty "
            "tilt_from_gravity tilt_uncertainty weibull_strength_summary"
        ),
        "uncertis.measurement.data.leakage_permutation": (
            "LeakagePermutationResult leakage_permutation_test"
        ),
        "uncertis.measurement.data.limits": (
            "JsonNumberText ResourceLimitError ResourceLimits load_json_limited "
            "load_jsonl_limited read_csv_rows_limited read_text_limited"
        ),
        "uncertis.measurement.data.measurand": (
            "Measurand MeasurandUndefinedError MeasurementProcedure VarianceShares "
            "variance_shares"
        ),
        "uncertis.measurement.data.provenance": (
            "ExperimentRun PROVENANCE_SCHEMA_VERSION ProvenanceGraph ProvenanceNode"
        ),
        "uncertis.measurement.data.quality": (
            "ClockAlignment CovarianceCheck HuberLocation InterpolatedSeries "
            "LINEAGE_SCHEMA_VERSION Lineage PairwiseCorrelation ProcessingStep "
            "QualityFlag QualityPolicy RobustScale check_covariance content_digest "
            "fit_clock huber_location interpolate_with_covariance pairwise_correlation "
            "quality_flags robust_scale"
        ),
        "uncertis.measurement.data.records": (
            "IndicationRecord IndicationTable REQUIRED_COLUMNS read_indications_csv "
            "records_to_csv"
        ),
        "uncertis.measurement.data.run_leakage": "RunLeakageReport check_run_leakage",
        "uncertis.measurement.data.structural_chain": (
            "ChainModalCalibration ThreeDofChain ThreeDofModes calibrate_chain_modal "
            "rayleigh_coefficients rayleigh_damping_ratios"
        ),
        "uncertis.measurement.dynamics.armax": (
            "ArmaxFit CascadeResponse OutputErrorFit SecondOrderSection armax_fit "
            "cascade_filter cascade_frequency_response cascade_polynomials "
            "output_error_fit sections_from_zpk"
        ),
        "uncertis.measurement.dynamics.arx": (
            "ArxFit arx_denominator_stable arx_fit arx_regression"
        ),
        "uncertis.measurement.dynamics.box_jenkins": (
            "BoxJenkinsCandidate BoxJenkinsFit BoxJenkinsOrderSelection "
            "box_jenkins_fit box_jenkins_prediction_errors box_jenkins_sensitivities "
            "select_box_jenkins_order"
        ),
        "uncertis.measurement.dynamics.deconvolution_filter_design": (
            "DeconvolutionFilterDesign FilterCoefficientUncertainty InputErrorBudget "
            "SensorResponse aligned_reference butterworth_lowpass "
            "design_deconvolution_filter filter_coefficient_uncertainty frequency_grid "
            "input_error_budget rational_sensor_response second_order_sensor_response"
        ),
        "uncertis.measurement.dynamics.deconvolution_regularized": (
            "RegularizedDeconvolution UncertainOperatorDeconvolution "
            "WienerDeconvolution circulant_matrix regularized_deconvolution "
            "uncertain_operator_deconvolution wiener_deconvolution"
        ),
        "uncertis.measurement.dynamics.dynamic_calibration": (
            "Deconvolution DynamicCalibrationFit FilterCovariance "
            "calibrate_second_order_frequency calibrate_second_order_step "
            "convolution_matrix deconvolution_penalty filter_matrix "
            "fir_filter_covariance first_order_exact_inverse iir_filter_covariance "
            "tikhonov_deconvolution"
        ),
        "uncertis.measurement.dynamics.iir_cascade_covariance": (
            "CascadeCovariance cascade_covariance cascade_sensitivity"
        ),
        "uncertis.measurement.dynamics.model_order": (
            "OrderCandidate OrderCriteria OrderSelection order_criteria "
            "select_armax_order select_arx_order"
        ),
        "uncertis.measurement.dynamics.output_error_order": (
            "OutputErrorCandidate OutputErrorCriteria OutputErrorOrderSelection "
            "SelectionFrequency asymptotic_overfit_probability output_error_criteria "
            "select_output_error_order selection_frequencies"
        ),
        "uncertis.measurement.dynamics.reference_response": (
            "KnownReferenceResponse ReferenceResponse SineReferenceResponse "
            "known_reference_response reference_response sine_reference_response"
        ),
        "uncertis.measurement.dynamics.sine_fit_frequency": (
            "ClockErrorEffect FourParameterFit FourParameterUncertainty ar1_covariance "
            "fit_sine_unknown_frequency sine_fit_ar1_clock_effect "
            "sine_fit_frequency_covariance sine_fit_frequency_jacobian"
        ),
        "uncertis.measurement.dynamics.state_space_id": (
            "StateSpaceCandidate StateSpaceFit StateSpaceOrderSelection "
            "armax_to_state_space canonical_state_space select_state_space_order "
            "state_space_fit state_space_prediction_errors "
            "state_space_predictor_stable state_space_sensitivities "
            "state_space_to_armax"
        ),
        "uncertis.measurement.dynamics.timing_calibration": (
            "DynamicCalibrationTimingEffect SineFit SineFitTimingEffect "
            "dynamic_calibration_timing_effect first_order_parameters "
            "first_order_response fit_first_order_calibration sine_fit sine_fit_gain "
            "sine_fit_timing_effect"
        ),
        "uncertis.measurement.dynamics.timing_transient": (
            "DelayEstimate DelayGainEffect StepFit StepSensitivities StepTimingEffect "
            "band_limited_correlation delay_gain_effect estimate_delay "
            "fit_step_response fitted_gain step_response step_response_sensitivities "
            "step_timing_effect"
        ),
        "uncertis.measurement.dynamics.timing_uncertainty": (
            "Sinusoid TimingMoments delay_phase_uncertainty jitter_amplitude_factor "
            "periodic_shift sinusoid_samples sinusoid_timing_moments "
            "spectral_derivative timing_error_moments"
        ),
        "uncertis.measurement.dynamics.tv_reconstruction": (
            "TvCertificate TvReconstruction tv_certificate tv_objective "
            "tv_piecewise_constant_solution tv_reconstruction"
        ),
        "uncertis.measurement.estimation.augmented_smoother": (
            "GaussianRule augmented_transform gaussian_rule non_additive_kalman_filter "
            "non_additive_rts_smoother"
        ),
        "uncertis.measurement.estimation.bias_drift": (
            "BiasDriftFusion BiasDriftModel BiasDriftRecord"
        ),
        "uncertis.measurement.estimation.bias_dynamics": (
            "BiasModelScore MeanRevertingBiasModel TrendingBiasModel "
            "bias_misspecification_study"
        ),
        "uncertis.measurement.estimation.bias_reversion_estimate": (
            "ReversionFit ReversionStudy bias_reversion_study fit_bias_reversion "
            "reversion_log_likelihood reversion_model reversion_score "
            "simulate_bias_readings"
        ),
        "uncertis.measurement.estimation.bias_reversion_profile": (
            "NoiseReversionFit NoiseReversionStudy ReversionIntervalStudy "
            "ReversionProfileInterval ReversionProfilePoint "
            "fit_bias_reversion_unknown_noise noisy_reversion_log_likelihood "
            "noisy_reversion_study reversion_interval_study reversion_profile_interval "
            "reversion_profile_log_likelihood"
        ),
        "uncertis.measurement.estimation.consistency": (
            "ConsistencyTest GlsFusion InconsistencyScreen KalmanRun "
            "NuisanceElimination chi_square_quantile eliminate_nuisance gls_fusion "
            "gls_fusion_from_source_graph linear_kalman_filter nees_statistics "
            "nees_test nis_statistics nis_test normalized_statistics_test "
            "screen_inconsistent"
        ),
        "uncertis.measurement.estimation.cubature_fifth_degree": (
            "FifthDegreeRule cubature5_expectation cubature5_kalman_filter "
            "cubature5_rts_smoother fifth_degree_rule"
        ),
        "uncertis.measurement.estimation.cubature_ninth_degree": (
            "Cubature9Moments NinthDegreeRule cubature9_expectation "
            "cubature9_transform ninth_degree_rule solve_ninth_degree_rule"
        ),
        "uncertis.measurement.estimation.cubature_seventh_degree": (
            "Cubature7Moments SeventhDegreeRule cubature7_expectation "
            "cubature7_transform seventh_degree_rule"
        ),
        "uncertis.measurement.estimation.cubature_seventh_filter": (
            "cubature7_kalman_filter cubature7_rts_smoother"
        ),
        "uncertis.measurement.estimation.cubature_smoother": (
            "CubatureFiltered CubatureSmoothed cubature_expectation "
            "cubature_kalman_filter cubature_rts_smoother cubature_unit_points"
        ),
        "uncertis.measurement.estimation.directional_cubature": (
            "DirectionalRule directional_cubature_transform directional_gaussian_rule"
        ),
        "uncertis.measurement.estimation.fusion": (
            "CovarianceIntersection FusionResult IdentifiabilityReport "
            "RandomWalkSteadyState SimulatedFilterError covariance_intersection "
            "fisher_information fuse_independent identifiability_report "
            "offset_intercept_jacobian random_walk_riccati random_walk_steady_state "
            "simulate_random_walk_filter"
        ),
        "uncertis.measurement.estimation.fusion_correlated": (
            "CholeskyTFusion CorrelatedGls assemble_block_covariance cholesky_t_fusion "
            "cholesky_t_log_likelihood common_mode_covariance correlated_gls_fusion"
        ),
        "uncertis.measurement.estimation.fusion_student_t": (
            "StudentTFusion independent_blocks solve_dof_equation student_t_fusion "
            "student_t_log_likelihood"
        ),
        "uncertis.measurement.estimation.multirate_fusion": (
            "AsyncFusion Innovation SensorMeasurement SmoothedRun async_fusion "
            "batch_gls_smoother constant_velocity_discretization "
            "first_order_discretization rts_smoother"
        ),
        "uncertis.measurement.estimation.positive_cubature": (
            "PositiveCubatureMoments PositiveRule positive_cubature_expectation "
            "positive_cubature_transform positive_gaussian_rule "
            "positive_rule_min_support"
        ),
        "uncertis.measurement.estimation.reverting_trend_bias": (
            "RevertingTrendBiasModel RevertingTrendFusion RevertingTrendRecord"
        ),
        "uncertis.measurement.estimation.unscented_smoother": (
            "UnscentedSmoothed unscented_rts_smoother unscented_weights"
        ),
        "uncertis.measurement.frames.attitude_interpolation": (
            "ComposedAttitude InterpolatedAttitude SampledAttitude "
            "compose_attitude_uncertainty interpolate_attitude "
            "rotate_at_time_second_order rotate_interpolated rotation_vector_of slerp"
        ),
        "uncertis.measurement.frames.attitude_second_order": (
            "SecondOrderAttitude interpolate_attitude_second_order "
            "squad_attitude_second_order"
        ),
        "uncertis.measurement.frames.attitude_squad": (
            "SquadAttitude rotate_squad squad squad_attitude squad_control_point "
            "squad_control_points"
        ),
        "uncertis.measurement.frames.attitude_trajectory": (
            "AngularVelocity AttitudePolynomial TimedRotation angular_velocity_at "
            "attitude_error_covariance euler_rate_matrix rotate_at_time rotation_zyx"
        ),
        "uncertis.measurement.frames.clock_model": (
            "ClockModel ConvertedTime fit_clock_model"
        ),
        "uncertis.measurement.frames.clock_steps": (
            "ExtrapolatedTime SteppedClockModel fit_stepped_clock_model"
        ),
        "uncertis.measurement.frames.date_forms": (
            "DayInterval OrdinalDate date_from_ordinal_date days_in_year "
            "format_ordinal_date format_reduced_date month_interval ordinal_date "
            "parse_ordinal_date parse_reduced_date year_interval"
        ),
        "uncertis.measurement.frames.earth_time": (
            "BULLETIN_A_PREDICTION BulletinAPrediction EARTH_ROTATION_OFFSET "
            "EARTH_ROTATION_RATE EarthTimeChain J2000_JD TDB_MINUS_TT_TERMS Ut1Epoch "
            "Ut1UtcTable besselian_year bulletin_a_ut1_minus_utc delta_t_seconds "
            "earth_angular_velocity earth_rotation_angle "
            "earth_rotation_angle_uncertainty earth_rotation_period_seconds "
            "greenwich_mean_sidereal_time julian_centuries_tt mjd_of_utc tdb_minus_tt "
            "tdb_minus_tt_at ut1_epoch ut2_minus_ut1 utc_to_earth_time"
        ),
        "uncertis.measurement.frames.leap_seconds": (
            "IANA_LEAP_SECOND_ROWS IANA_LEAP_SECOND_TABLE LEAP_LIST_EXPIRES_NTP "
            "LEAP_LIST_LAST_UPDATE_NTP LEAP_LIST_PRINTED_HASH NTP_EPOCH UtcCalendar "
            "date_to_ntp leap_list_hash ntp_to_date parse_iso8601_utc tai_minus_utc "
            "tai_to_utc_calendar utc_calendar_to_tai utc_text_to_tai"
        ),
        "uncertis.measurement.frames.posix_time_zone": (
            "LocalInstant LocalResolution PosixTimeZone Transition TransitionRule "
            "civil_from_unix_seconds days_from_civil local_to_utc parse_posix_tz "
            "unix_seconds_from_civil"
        ),
        "uncertis.measurement.frames.rotation_uncertainty": (
            "PropagatedPoint UncertainLink propagate_through_links "
            "rotate_with_attitude_uncertainty_second_order"
        ),
        "uncertis.measurement.frames.rotations": (
            "FrameGraph Quaternion rotate_with_attitude_uncertainty "
            "rotation_to_quaternion skew"
        ),
        "uncertis.measurement.frames.sidereal_time": (
            "EQUATION_OF_EQUINOXES_COMPLEMENTARY_TERMS LunisolarArguments "
            "MEAN_OBLIQUITY_J2000_ARCSEC NUTATION_LONGITUDE_TERMS_1_TO_30 "
            "SiderealTimes equation_of_equinoxes_arcsec "
            "equation_of_equinoxes_complementary_arcsec equation_of_equinoxes_seconds "
            "greenwich_apparent_sidereal_time local_sidereal_time lunisolar_arguments "
            "mean_obliquity_arcsec nutation_in_longitude_arcsec "
            "polar_motion_latitude_degrees polar_motion_longitude_correction_arcsec "
            "polar_motion_longitude_degrees sidereal_times tio_locator_arcsec "
            "wobble_matrix"
        ),
        "uncertis.measurement.frames.time_calendar": (
            "OffsetReading WeekDate date_from_week format_iso8601_date iso_week_date "
            "offset_text_to_tai parse_iso8601 parse_iso8601_date tai_to_offset_text "
            "weeks_in_iso_year"
        ),
        "uncertis.measurement.frames.time_frames": (
            "DEFAULT_SCALE_OFFSETS FrameRotation FramedVector LeapSecondTable "
            "ScaleOffsets add_framed convert_scale elapsed_converted subtract_framed"
        ),
        "uncertis.measurement.inference.correlation_builders": (
            "ar1_correlation ar1_index_covariance exponential_correlation "
            "exponential_decay_covariance"
        ),
        "uncertis.measurement.inference.functional_band": (
            "MeanBand simultaneous_mean_band"
        ),
        "uncertis.measurement.inference.functional_mean_curves": (
            "MeanCurveTestResult mean_curve_permutation_test"
        ),
        "uncertis.measurement.inference.functional_regression": (
            "ConcurrentBand FunctionalPCA concurrent_functional_band functional_pca"
        ),
        "uncertis.measurement.inference.functional_two_sample": (
            "DifferenceBand PermutationTestResult functional_permutation_test "
            "mean_difference_band"
        ),
        "uncertis.measurement.inference.gibbs_matern": (
            "gibbs_matern_correlation gibbs_matern_covariance"
        ),
        "uncertis.measurement.inference.imputation": "PooledEstimate rubin_pool",
        "uncertis.measurement.inference.imputation_lr": (
            "LikelihoodRatioTest barnard_rubin_df likelihood_ratio_d3 "
            "multivariate_wald_d1_reiter observed_data_df reiter_df"
        ),
        "uncertis.measurement.inference.imputation_stacked_lr": (
            "CommonMeanFit StackedLikelihoodRatioTest common_mean_dimensions "
            "fit_common_mean impute_normal_rows multivariate_normal_loglik "
            "stacked_lr_test stacked_lr_test_from_data"
        ),
        "uncertis.measurement.inference.imputation_vector": (
            "MultivariateWaldTest PooledStatisticTest VectorPooledEstimate "
            "d1_degrees_of_freedom multivariate_wald_d1 pool_chi_square_d2 "
            "rubin_pool_vector"
        ),
        "uncertis.measurement.inference.initial_sequence": (
            "InitialSequence greatest_convex_minorant initial_sequence_estimates "
            "initial_sequence_thinned_sampler initial_sequence_thinning_rule"
        ),
        "uncertis.measurement.inference.likelihood_subspace": (
            "LikelihoodInformedSubspace SubspaceTruncationError "
            "likelihood_informed_subspace_linear"
        ),
        "uncertis.measurement.inference.missing_sensitivity": (
            "DeltaResult MeanConclusion TippingPoint delta_adjusted_estimate "
            "delta_analysis delta_sensitivity normal_imputations tipping_point"
        ),
        "uncertis.measurement.inference.nonstationary_correlation": (
            "FieldPosterior gaussian_field_posterior gibbs_correlation "
            "gibbs_covariance squared_exponential_correlation warped_correlation "
            "warped_covariance"
        ),
        "uncertis.measurement.inference.posterior_mean_lowrank": (
            "LowRankMeanBasis LowRankMeanRisk posterior_mean_low_rank"
        ),
        "uncertis.measurement.inference.posterior_quantile_sensitivity": (
            "PowerScalingQuantileSensitivity QuantileSensitivity perturbed_quantile "
            "power_scaling_quantile_sensitivity quantile_bandwidth "
            "quantile_sensitivity weighted_quantile"
        ),
        "uncertis.measurement.inference.posterior_sensitivity": (
            "PosteriorMoments PosteriorSensitivity PowerScalingSensitivity "
            "contaminated_moments contamination_sensitivity perturbation_sensitivity "
            "perturbed_moments power_scaled_moments power_scaling_sensitivity "
            "product_grid weighted_moments"
        ),
        "uncertis.measurement.inference.profile_likelihood_sbc": (
            "ProfileAdapterResult RobustFusion SbcResult conjugate_normal_sbc "
            "numerical_hessian profile_adapter robust_fusion sbc_from_ranks "
            "simulation_based_calibration"
        ),
        "uncertis.measurement.inference.sbc_thinning": (
            "ThinningRule thin_chain thinned_posterior_sampler thinning_rule"
        ),
        "uncertis.measurement.inference.sbc_vector": (
            "PowerScaledNormal PowerScalingEstimate VectorSbcResult conjugate_mvn_sbc "
            "power_scaled_normal_posterior power_scaling_importance vector_sbc"
        ),
        "uncertis.measurement.inference.structured_covariance": (
            "BlockDiagonalMatrix StructuredCovariance SymmetricToeplitz "
            "covariance_trace_estimate diagonal_plus_low_rank exact_trace "
            "goal_variance"
        ),
        "uncertis.measurement.quality_control.interlaboratory": (
            "ConsensusFit ConsensusInterval ConsensusMonteCarlo DegreeOfEquivalence "
            "ProficiencyScores ResultCombination combine_results consensus_monte_carlo "
            "consensus_value degrees_of_equivalence leave_one_out "
            "participant_covariance proficiency_scores uncertainty_degrees_of_freedom"
        ),
        "uncertis.measurement.quality_control.monitor_baseline_ar1": (
            "Ar1Fit CusumLimitCurve EstimatedBaselineChart EstimatedBaselineStudy "
            "ar1_log_likelihood ar1_observed_information ar1_score ar1_simulate "
            "bootstrap_limit_multiplier cusum_limit_curve cusum_peak "
            "estimated_baseline_chart estimated_baseline_false_alarm_study fit_ar1 "
            "known_limit_table known_parameter_cusum_limit"
        ),
        "uncertis.measurement.quality_control.monitor_delay_ar1": (
            "cusum_arl_ar1 cusum_delay_ar1 cusum_residual_delay ewma_arl_ar1 "
            "ewma_delay_ar1 ewma_residual_delay"
        ),
        "uncertis.measurement.quality_control.monitor_dependence": (
            "FalseAlarmStudy false_alarm_study"
        ),
        "uncertis.measurement.quality_control.monitor_ewma_baseline": (
            "BaselineChartStudy EstimatedBaselineLimit EstimatedBaselineRunLength "
            "ewma_arl_estimated_baseline ewma_baseline_conditional_arl "
            "ewma_estimated_baseline_study ewma_exceedance_probability "
            "ewma_limit_estimated_baseline ewma_width_for_arl"
        ),
        "uncertis.measurement.quality_control.monitor_ewma_baseline_ar1": (
            "EstimatedEwmaChart EstimatedEwmaStudy EwmaLimitCurve EwmaRunLengthStudy "
            "estimated_ewma_chart estimated_ewma_false_alarm_study ewma_ar1_variance "
            "ewma_bootstrap_limit_multiplier ewma_direct_limit "
            "ewma_false_alarm_probability ewma_limit_curve ewma_peak "
            "ewma_run_length_study known_ewma_limit_table known_parameter_ewma_limit"
        ),
        "uncertis.measurement.quality_control.monitor_steady_ar1": (
            "EstimatedLimitStudy cusum_estimated_phi_study cusum_limit_correction "
            "cusum_limit_for_arl_ar1 cusum_residual_steady_delay "
            "cusum_steady_delay_ar1 ewma_estimated_phi_study ewma_limit_correction "
            "ewma_limit_for_arl_ar1 ewma_residual_steady_delay ewma_steady_delay_ar1 "
            "lag_one_estimate_law"
        ),
        "uncertis.measurement.quality_control.monitor_two_sided": (
            "combine_one_sided_arls cusum_lattice_arl "
            "cusum_lattice_signal_probabilities cusum_signal_probabilities "
            "cusum_two_sided_arl cusum_two_sided_arl_combined"
        ),
        "uncertis.measurement.quality_control.monitor_two_sided_ar1": (
            "RunLengthStudy cusum_lattice_dar1_arl cusum_lattice_dar1_limit "
            "cusum_lattice_dar1_signal_probabilities cusum_markov_lattice_arl "
            "cusum_markov_lattice_signal_probabilities cusum_two_sided_arl_ar1 "
            "cusum_two_sided_limit_ar1 cusum_two_sided_residual_arl "
            "cusum_two_sided_run_length_study cusum_two_sided_signal_probabilities_ar1 "
            "dar1_chain"
        ),
        "uncertis.measurement.quality_control.monitors": (
            "CusumMonitor EwmaMonitor cusum_arl ewma_arl"
        ),
        "uncertis.measurement.quality_control.msa": (
            "CrossedGaugeStudy NestedLevels NestedReading OneWayComponents "
            "TwoWayComponents crossed_gauge_study gauge_biases nested_levels "
            "one_way_components one_way_from_summaries two_way_components"
        ),
        "uncertis.measurement.quality_control.msa_bayes_arl": (
            "BayesianVarianceComponents EstimatedBaselineArl GaugeLayout "
            "GibbsConditionalLaw GibbsState InverseGammaPrior "
            "crossed_cluster_bootstrap crossed_layout ewma_arl_estimated "
            "ewma_conditional_arl full_conditional_laws gibbs_variance_components "
            "log_joint_density one_way_layout shewhart_arl_estimated "
            "shewhart_conditional_arl"
        ),
        "uncertis.measurement.quality_control.msa_destructive_intervals": (
            "DestructiveIntervalCoverage DestructiveOperatorIntervals "
            "destructive_operator_intervals simulate_destructive_interval_coverage"
        ),
        "uncertis.measurement.quality_control.msa_destructive_operators": (
            "DestructiveOperatorSimulation DestructiveOperatorStudy "
            "destructive_operator_study simulate_destructive_operator_study"
        ),
        "uncertis.measurement.quality_control.msa_intervals": (
            "CheckStandardLimits ComponentInterval CrossedBootstrap "
            "CrossedMlsIntervals HierarchicalConsensus MonitorTrace NestedGaugeStudy "
            "PhaseTwoResult TauSquaredInterval check_standard_monitor "
            "crossed_mls_intervals crossed_parametric_bootstrap hierarchical_consensus "
            "mls_interval nested_gauge_study phase_one_check_standard "
            "phase_two_shewhart tau2_q_profile_interval"
        ),
        "uncertis.measurement.quality_control.msa_nested_destructive": (
            "DestructiveGaugeStudy DestructiveIntervals NestedIntervals "
            "destructive_gauge_intervals destructive_gauge_study "
            "nested_gauge_intervals satterthwaite_interval share_interval"
        ),
        "uncertis.measurement.quality_control.msa_operator_layouts": (
            "MultiStageNestedStudy UnbalancedOperatorAnova UnbalancedOperatorRemlFit "
            "UnbalancedOperatorSimulation fit_unbalanced_operator_reml "
            "multistage_expected_mean_squares multistage_nested_study "
            "simulate_unbalanced_operator_layout unbalanced_operator_anova "
            "unbalanced_operator_restricted_loglik "
            "unbalanced_operator_score_information"
        ),
        "uncertis.measurement.quality_control.msa_pivotal": (
            "CrossedPivotalIntervals PivotalInterval crossed_pivotal_intervals "
            "pivotal_combination_interval"
        ),
        "uncertis.measurement.quality_control.msa_unbalanced_nested": (
            "NestedRemlFit NestedRemlStudy fit_nested_reml nested_reml_study "
            "nested_restricted_loglik nested_score_information"
        ),
        "uncertis.measurement.quality_control.nested_reml_depth": (
            "NestedDepthFit NestedDepthStudy fit_nested_depth_reml "
            "nested_depth_reml_study nested_depth_restricted_loglik "
            "nested_depth_score_information"
        ),
        "uncertis.measurement.quality_control.unbalanced_studies": (
            "ChartConstants ChartLimits NoninferiorityResult RandomEffectsMeta "
            "RuleSignal ShewhartChart UnbalancedGaugeStudy VarianceInterval "
            "VaryingTruthAgreement c4_constant chart_constants d2_constant d3_constant "
            "individuals_chart noninferiority_from_samples noninferiority_test "
            "random_effects_meta repeated_agreement_varying_truth "
            "unbalanced_gauge_study western_electric_signals xbar_r_chart xbar_s_chart"
        ),
        "uncertis.measurement.signal.allan_edf": (
            "SP1065_EDF_ESTIMATORS Sp1065Edf modified_total_variance_edf sp1065_edf "
            "total_variance_edf"
        ),
        "uncertis.measurement.signal.chain_stages": (
            "CrossChannelNoiseStage ExtendedMeasurementChain HeteroscedasticNoiseStage "
            "HysteresisStage LikelihoodStatus OutlierMixtureNoiseStage "
            "TemperatureLinearization TemperatureResponseStage as_extended "
            "exact_log_likelihood"
        ),
        "uncertis.measurement.signal.greenhall_edf": (
            "GREENHALL_ALPHAS GREENHALL_KINDS GreenhallEdf greenhall_riley_edf "
            "greenhall_sw greenhall_sx greenhall_sz stability_variance_edf"
        ),
        "uncertis.measurement.signal.instrument_chain": (
            "AccuracyStatement ChainResult ChainStage ClipStage DriftStage "
            "InstrumentSpec Linearization MeasurementChain NoiseStage QuantizeStage "
            "ResponseStage"
        ),
        "uncertis.measurement.signal.instrument_chain_estimation": (
            "AgingSmootherResult AgingVarianceFit AgingVarianceInterval "
            "AgingVarianceStudy EstimatorSummary QuantizationBiasStudy "
            "QuantizedVarianceFit aging_smoother aging_variance_intervals "
            "aging_variance_study code_log_likelihood code_profile_log_likelihood "
            "fit_aging_variances fit_variance_from_codes quantization_bias_study "
            "quantize_readings"
        ),
        "uncertis.measurement.signal.instrument_chain_inference": (
            "AgingFilterResult AgingModel AgingPrediction HeteroscedasticFit "
            "LevelStatistics SlopeCoverage SlopeInterval StateProcess aging_filter "
            "fit_variance_function level_statistics predict_aging "
            "profile_slope_interval simulate_aging_record simulate_level_readings "
            "slope_interval_coverage variance_log_likelihood wald_interval"
        ),
        "uncertis.measurement.signal.instrument_chain_influence": (
            "HysteresisLoop INFLUENCE_INPUTS InfluenceLinearization "
            "InfluencePropagation InfluenceResponseStage KnownPathPlayStage "
            "NoiseComponent PlayScan QuantizedLawMoments chain_quantized_code_laws "
            "chain_quantized_log_likelihood hysteresis_loop noise_components "
            "quantized_code_law quantized_law_moments quantized_log_likelihood "
            "simulate_quantized_codes"
        ),
        "uncertis.measurement.signal.instrument_chain_rounded_aging": (
            "AgingLeastSquares RoundedAgingFit RoundedAgingStudy RoundedAgingSummary "
            "fit_rounded_aging least_squares_aging rounded_aging_derivatives "
            "rounded_aging_log_likelihood rounded_aging_study"
        ),
        "uncertis.measurement.signal.instruments": (
            "AffineResponse Backlash ExposureOperator FirstOrderSensor "
            "GaussianQuantizedChain LatentFit PolynomialResponse QuantizedReading "
            "Quantizer ReadingMoments ResolutionAssessment "
            "affine_observation_covariance dead_band resolution_assessment "
            "rotation_matrix small_angle_rotation"
        ),
        "uncertis.measurement.signal.multitaper": (
            "DeviationInterval SlepianSpectrum SlepianTapers deviation_edf "
            "deviation_interval slepian_concentration slepian_multitaper_psd "
            "slepian_tapers"
        ),
        "uncertis.measurement.signal.multitaper_line_jackknife": (
            "HarmonicFTest JackknifeEstimate JackknifeSpectrum harmonic_f_critical "
            "harmonic_f_power harmonic_f_pvalue harmonic_f_test harmonic_noncentrality "
            "jackknife_log_estimate jackknife_multitaper_psd"
        ),
        "uncertis.measurement.signal.noise_models": (
            "Dither DitherMoments DitheredReading FlickerApproximation GaussMarkov "
            "LinearDrift NoiseModel RandomWalk WhiteNoise dither_moments "
            "dithered_reading jitter_variance_first_order sample_with_jitter "
            "sinusoid_jitter_mse"
        ),
        "uncertis.measurement.signal.signal": (
            "ArmaMeanFit SpectralDensity StabilityEstimate WindowConstants "
            "ZohFirstOrder arma_mean_fit continuous_first_order_step dft "
            "first_order_step_response hann_window idft long_run_mean_uncertainty "
            "parseval_residual rfft stability_estimate stability_suite welch_psd "
            "window_constants zoh_first_order"
        ),
        "uncertis.measurement.signal.spectral": (
            "AllanInterval CrossSpectrum LombScargle MultitaperDensity "
            "NoiseIdentification SecondOrderSensor ShortTimeFourier "
            "SinusoidDynamicError ZohSecondOrder allan_confidence_interval "
            "allan_deviation_interval allan_edf cross_spectrum identify_noise_lag1 "
            "lomb_scargle multitaper_psd sine_tapers stft"
        ),
        "uncertis.measurement.signal.spectral_adaptive": (
            "AdaptiveBin AdaptiveSpectrum adaptive_combine adaptive_multitaper_psd "
            "adaptive_weight_squares ar_autocovariance ar_spectrum "
            "eigenspectrum_expectation"
        ),
        "uncertis.measurement.signal.theo1": (
            "THEO1_MIN_PRINTED_M THEO1_TAU_FACTOR Theo1Estimate theo1_bias "
            "theo1_bias_corrected theo1_edf theo1_estimate theo1_from_frequency "
            "theo1_tau"
        ),
        "uncertis.measurement.traceability.calibration_intervals": (
            "CheckTrigger IntervalAction OIML_D10_METHODS StaircaseStep UsageStatus "
            "check_trigger staircase_history staircase_step usage_status"
        ),
        "uncertis.measurement.traceability.dcc_io": (
            "DCC_NAMESPACE DCC_SCHEMA_VERSION DccDocument DccQuantity SI_NAMESPACE "
            "read_dcc read_dcc_file write_dcc"
        ),
        "uncertis.measurement.traceability.drift_models": (
            "FittedIntervalRecommendation HoldoutDriftCheck fitted_drift_risks "
            "holdout_drift_check recalibration_interval_from_fit"
        ),
        "uncertis.measurement.traceability.drift_nonlinear": (
            "DriftHistory ExponentialDriftFit ExponentialDriftPrediction "
            "HierarchicalDriftFit HierarchicalDriftPrediction fit_exponential_drift "
            "fit_hierarchical_drift"
        ),
        "uncertis.measurement.traceability.multi_parent_chains": (
            "DagNode DriftObservation LinearDriftFit ParentLink TraceabilityDag "
            "fit_linear_drift"
        ),
        "uncertis.measurement.traceability.oot_age_detection_piecewise": (
            "AgeDetection PiecewiseBrownianFit aged_checked_cost_rate "
            "aged_checked_cycle fit_piecewise_brownian optimal_aged_checked_age "
            "piecewise_brownian_loglikelihood piecewise_brownian_stay_probability "
            "simulate_aged_checked_replacement"
        ),
        "uncertis.measurement.traceability.oot_check_count_detection": (
            "CheckCountDetection CheckCountFit CheckHistory DetectionTrendTest "
            "check_count_cost_rate check_count_cycle check_history_loglikelihood "
            "detection_trend_test fit_check_count_detection fit_fading_detection "
            "optimal_check_count_age simulate_check_count_replacement "
            "simulate_check_histories"
        ),
        "uncertis.measurement.traceability.oot_covariates_modes": (
            "CompetingWeibullFit CovariateWeibullFit ModeRecord "
            "competing_loglikelihood covariate_weibull_loglikelihood "
            "fit_competing_weibull fit_covariate_weibull mode_cumulative_incidence"
        ),
        "uncertis.measurement.traceability.oot_cure_checked": (
            "CheckedCycle CheckedReplacementCosts CovariatePath OptimalCheckedAge "
            "TimeVaryingCureFit checked_age_replacement_cost_rate "
            "checked_expected_cycle covariate_path_hazard fit_tv_cure_weibull "
            "optimal_checked_age simulate_checked_age_replacement "
            "tv_cure_weibull_loglikelihood tv_cure_weibull_scores"
        ),
        "uncertis.measurement.traceability.oot_frailty_imperfect": (
            "FrailtyWeibullFit ImperfectCheckCosts ImperfectCheckedCycle "
            "OptimalImperfectCheckedAge fit_frailty_weibull "
            "frailty_weibull_loglikelihood frailty_weibull_scores "
            "imperfect_checked_cost_rate imperfect_checked_cycle "
            "optimal_imperfect_checked_age simulate_imperfect_checked_replacement"
        ),
        "uncertis.measurement.traceability.oot_frailty_inverse_gaussian": (
            "FrailtyLawComparison GammaFrailtyCovariateFit InverseGaussianFrailtyFit "
            "compare_frailty_laws fit_gamma_frailty_covariate "
            "fit_inverse_gaussian_frailty gamma_frailty_covariate_loglikelihood "
            "gamma_frailty_covariate_scores inverse_gaussian_frailty_density "
            "inverse_gaussian_frailty_loglikelihood inverse_gaussian_frailty_moment "
            "inverse_gaussian_frailty_scores"
        ),
        "uncertis.measurement.traceability.oot_frailty_law_bootstrap": (
            "FrailtyLawDirection FrailtyLawStudy FrailtyLawTest bootstrap_p_value "
            "draw_frailty frailty_law_bootstrap_test frailty_law_level_study "
            "simulate_frailty_groups"
        ),
        "uncertis.measurement.traceability.oot_frailty_quadrature": (
            "GammaFrailtyRule QuadratureFrailtyFit QuadratureLikelihood "
            "fit_quadrature_frailty frailty_variance_slope gamma_frailty_rule "
            "quadrature_frailty_loglikelihood quadrature_frailty_scores"
        ),
        "uncertis.measurement.traceability.oot_interval_brownian": (
            "BrownianDriftFit BrownianIntervalRecommendation IntervalOotRecord "
            "IntervalWeibullFit brownian_interval brownian_loglikelihood "
            "brownian_stay_probability fit_brownian_drift fit_interval_weibull "
            "interval_record_from_checks interval_weibull_loglikelihood"
        ),
        "uncertis.measurement.traceability.oot_noisy_replacement": (
            "AgeReplacementCosts FilteredState NoisyBrownianFit OptimalReplacementAge "
            "ReplacementSimulation age_replacement_cost_rate filtered_stay_probability "
            "fit_noisy_brownian noisy_brownian_filter noisy_brownian_loglikelihood "
            "optimal_replacement_age simulate_age_replacement"
        ),
        "uncertis.measurement.traceability.oot_shape_replacement": (
            "CovariateReplacementAge ShapeCovariateWeibullFit "
            "covariate_replacement_age covariate_replacement_ages "
            "fit_shape_covariate_weibull shape_covariate_weibull_information "
            "shape_covariate_weibull_loglikelihood shape_covariate_weibull_scores"
        ),
        "uncertis.measurement.traceability.oot_stay_uncertainty_break": (
            "BreakLikelihoodRatioTest BreakTimeFit StayProbabilityUncertainty "
            "break_likelihood_ratio_test fit_at_break_time fit_break_time "
            "stay_probability_uncertainty"
        ),
        "uncertis.measurement.traceability.oot_survival": (
            "CostModel CostOptimalInterval ExponentialOotFit OotRecord "
            "WeibullIntervalRecommendation WeibullOotFit cost_optimal_interval "
            "fit_exponential_oot fit_weibull_oot weibull_cost_rate weibull_interval "
            "weibull_loglikelihood"
        ),
        "uncertis.measurement.traceability.traceability": (
            "CalibrationCertificate CertificateStatus IntervalRecommendation "
            "LinearDriftModel TraceabilityGraph TraceabilityNode TraceabilityState "
            "ValidityAssessment recalibration_interval"
        ),
    },
    "uncertis.measurement.design": {
        "uncertis.measurement.design.bayesian.expected_gain": (
            "BayesianDesignProblem Condition GreedyDesignResult "
            "InformationGainEstimate expected_information_gain greedy_design "
            "laplace_information_gain linear_gaussian_information_gain "
            "linearized_information_gain nested_monte_carlo_information_gain"
        ),
        "uncertis.measurement.design.bayesian.nested_control": (
            "LinearizedExperiment ReducedEigEstimate VarianceReductionRow "
            "VarianceReductionStudy linearize_experiment nested_eig_with_control "
            "variance_reduction_study"
        ),
        "uncertis.measurement.design.bayesian.nested_importance": (
            "ImportanceEigEstimate ImportanceReductionRow ImportanceReductionStudy "
            "InnerEvidence LaplaceProposal importance_evidence "
            "importance_reduction_study laplace_proposal nested_eig_importance "
            "prior_proposal"
        ),
        "uncertis.measurement.design.bayesian.nonlinear": (
            "EIGEstimate NonlinearDesignResult NonlinearExperimentModel "
            "contrastive_lower_bound_eig estimate_eig exhaustive_nonlinear_design "
            "exponential_decay_model greedy_nonlinear_design laplace_eig "
            "nested_monte_carlo_eig source_location_model"
        ),
        "uncertis.measurement.design.bayesian.optimization": (
            "ACQUISITIONS BayesianOptimizationResult INITIAL_DESIGNS ThompsonDraw "
            "bayesian_optimization confidence_bound constrained_expected_improvement "
            "expected_improvement gaussian_process_joint_posterior gp_ucb_beta "
            "improvement_function knowledge_gradient log_expected_improvement "
            "log_improvement_function probability_of_feasibility thompson_sample"
        ),
        "uncertis.measurement.design.blocking.alias_tables": (
            "AliasEffectTable AliasedEffect FoldoverAliasing InterblockFit "
            "alias_effect_table combined_contrast_variance empirical_alias_sets "
            "foldover_aliasing interblock_analysis interblock_weights nist_label "
            "word_from_nist_label"
        ),
        "uncertis.measurement.design.blocking.crossover": (
            "CarryoverBalance CrossoverDesign CrossoverFit FiniteField MolsCheck "
            "Resolvability affine_plane_from_mols analyze_crossover carryover_balance "
            "check_mols check_resolution finite_field graeco_latin_pair mols "
            "resolvability williams_design"
        ),
        "uncertis.measurement.design.blocking.incomplete_blocks": (
            "BalancedIncompleteBlockDesign BibdAnova BibdCheck BibdParameters BibdPlan "
            "BibdRun ConstrainedMixtureDesign DIFFERENCE_SETS FaceCentroid "
            "GraecoLatinAnova GraecoLatinPlan METHOD_BIBD METHOD_GRAECO_LATIN "
            "MixtureFeasibility affine_plane_bibd all_subsets_bibd analyze_bibd "
            "analyze_bibd_plan analyze_graeco_latin_square "
            "audit_blocks_ext_randomization bibd_parameters check_bibd "
            "constrained_mixture_design constrained_mixture_feasibility cyclic_bibd "
            "difference_set_bibd extreme_vertices is_graeco_latin_square "
            "orthogonal_latin_squares randomized_bibd randomized_graeco_latin "
            "reproduce_blocks_ext_randomization run_sheet_csv run_sheet_markdown "
            "run_sheet_rows"
        ),
        "uncertis.measurement.design.blocking.kenward_roger": (
            "ClassicalSplitPlotTest CrossoverCarryoverFit LagBalance "
            "SplitPlotEffectTest SplitPlotKRFit analyze_crossover_carryover "
            "analyze_split_plot_kr classical_split_plot_anova "
            "complete_permutation_design extra_period_design lag_balance"
        ),
        "uncertis.measurement.design.blocking.mixture_crossover": (
            "BoundedMixtureCandidates BoundedScheffeFit FixedSubjectComparison "
            "GraecoLatinCount PseudoCoefficientMap RandomSubjectCrossoverFit "
            "analyze_crossover_random_subjects bounded_mixture_candidates "
            "compare_with_fixed_subject_ls count_graeco_latin_pairs "
            "enumerate_vertices_bruteforce fit_scheffe_bounded from_pseudo_components "
            "graeco_latin_direct_product graeco_latin_square prime_power_factors "
            "pseudo_coefficient_map subject_mean_spread to_pseudo_components"
        ),
        "uncertis.measurement.design.blocking.orthogonal_mate_search": (
            "GraecoLatinSearch MateSearch OrthogonalMateNotFound "
            "TransversalEnumeration enumerate_transversals find_orthogonal_mate "
            "graeco_latin_square_search latin_cycle_switch random_latin_square "
            "search_graeco_latin_square"
        ),
        "uncertis.measurement.design.blocking.partially_balanced_blocks": (
            "CombinedIncompleteBlockFit GroupDivisibleCheck GroupDivisibleDesign "
            "GroupDivisibleEfficiency GroupDivisibleParameters IncompleteBlockStudy "
            "IntrablockFit analyze_ibd_combined analyze_ibd_intrablock "
            "check_group_divisible cyclic_group_divisible ibd_concurrence_matrix "
            "ibd_information_matrix ibd_recovery_study ibd_reml_objective "
            "transversal_group_divisible"
        ),
        "uncertis.measurement.design.blocking.protocols": (
            "BlockRun ExperimentProtocol LatinSquareAnova LatinSquarePlan "
            "METHOD_LATIN_SQUARE METHOD_RANDOMIZED_BLOCKS ProtocolFactor "
            "RandomizationRecord RandomizedBlockPlan analyze_latin_square "
            "audit_randomization cyclic_latin_square is_complete_block is_latin_square "
            "randomized_complete_block randomized_latin_square reproduce_randomization"
        ),
        "uncertis.measurement.design.blocking.run_order": (
            "PlannedRun RunPlan order_level_correlation randomized_run_order "
            "standard_run_order"
        ),
        "uncertis.measurement.design.blocking.three_class_blocks": (
            "AssociationScheme SchemeCheck SchemeEigenspace ThreeClassCheck "
            "ThreeClassDesign ThreeClassEfficiency ThreeClassParameters "
            "check_scheme_eigenstructure check_three_class cubic_product_design "
            "cubic_scheme product_blocks rectangular_product_design rectangular_scheme "
            "scheme_axioms"
        ),
        "uncertis.measurement.design.factorial.mixed_aberration": (
            "HadamardSearch MixedWordLength column_subset_pattern hadamard_columns "
            "hadamard_matrix is_hadamard minimum_aberration_hadamard "
            "mixed_exact_pattern mixed_word_length_pattern orthonormal_contrasts"
        ),
        "uncertis.measurement.design.factorial.mixtures": (
            "ScheffeFit check_mixture fit_scheffe pseudo_components scheffe_matrix "
            "scheffe_terms simplex_centroid simplex_lattice"
        ),
        "uncertis.measurement.design.factorial.two_level": (
            "AugmentedDesign Estimability Factor FractionalFactorial LenthResult "
            "MinimumAberration PB12_GENERATOR RandomizationTest TwoLevelEffects "
            "aberration_vector box_behnken central_composite check_estimability "
            "column_randomization_test decode_rows definitive_screening effect_column "
            "foldover foldover_design fractional_factorial full_factorial lenth_test "
            "minimum_aberration multiply_words paley_conference_matrix "
            "plackett_burman_12 randomization_test randomize_rows two_level_effects"
        ),
        "uncertis.measurement.design.factorial.word_length_pattern": (
            "GeneralizedWordLength ProjectionAberration compare_aberration "
            "generalized_word_length_pattern j_characteristic minimum_aberration_index "
            "projection_aberration_ranking"
        ),
        "uncertis.measurement.design.information.ar1": (
            "Ar1Design ar1_covariance ar1_information ar1_precision best_ar1_ordering "
            "best_ar1_spacing"
        ),
        "uncertis.measurement.design.information.covariance": (
            "DesignScore ParameterGaussianModel fixed_covariance_model rank_designs"
        ),
        "uncertis.measurement.design.information.fisher_trace": (
            "FisherTraceEstimate MatrixFreeGaussianFisher gaussian_fisher_trace_term "
            "matrix_free_gaussian_fisher_information"
        ),
        "uncertis.measurement.design.information.frequency": (
            "ArmaNoise InformationGap InputSpectrum TransferFunctionModel arma_input "
            "convergence_gaps multisine_frequency_sets multisine_input "
            "rank_input_spectra"
        ),
        "uncertis.measurement.design.information.heteroscedastic": (
            "HeteroscedasticDesign HeteroscedasticInformation HeteroscedasticModel "
            "best_heteroscedastic_design heteroscedastic_information "
            "heteroscedastic_log_density heteroscedastic_score noise_of_mean "
            "point_information simulate_readings"
        ),
        "uncertis.measurement.design.information.quantized": (
            "BinLaw QuantizedDesign QuantizedInformation Quantizer best_dither_width "
            "best_quantized_design bin_probabilities quantized_information "
            "quantized_point_information quantized_score relative_information_loss "
            "simulate_quantized_readings subtractive_density"
        ),
        "uncertis.measurement.design.information.quantized_tails": (
            "IntervalLikelihood LogBinMass censored_log_likelihood code_log_bin_mass "
            "log_bin_mass quantizer_log_bin_mass truncated_log_likelihood"
        ),
        "uncertis.measurement.design.metrology.budgeted_sequential": (
            "BudgetedExchangeResult CostLine NuisanceElimination "
            "NuisanceInformationGain QuantizedFisherInformation SequentialChoice "
            "SequentialRun SequentialStep budgeted_exchange_design "
            "linear_gaussian_posterior_update next_measurement_choice "
            "nuisance_information_gain quantized_gaussian_fisher_information "
            "schur_complement_information shared_offset_joint_information_gain "
            "simulate_sequential_design"
        ),
        "uncertis.measurement.design.metrology.gain": (
            "AllocationScore AllocationSearch COptimalResult GaussianFisherInformation "
            "MeasurementAwareDesignProblem RoundingReport c_optimal_design "
            "calibration_information_gain gaussian_fisher_information "
            "line_c_optimal_masses line_prediction_variance "
            "readings_for_information_fraction round_design_with_report "
            "search_calibration_allocation shared_offset_covariance "
            "shared_offset_information_gain shared_offset_information_limit"
        ),
        "uncertis.measurement.design.metrology.gain_estimators": (
            "ChangeoverCostReport ChangeoverCosts ChangeoverDesignResult "
            "DesignGainEstimate GoalOrientedDesign InnerBudgetRow InnerBudgetStudy "
            "best_run_order changeover_exchange_design enumerate_changeover_design "
            "estimate_design_information_gain exact_design_information_gain "
            "goal_oriented_exchange_design goal_oriented_variance inner_budget_study "
            "run_order_cost"
        ),
        "uncertis.measurement.design.metrology.goal_gain": (
            "GoalDesignResult GoalGain GoalGainEstimate RankedGoalDesign "
            "best_goal_design linear_target_information_gain linearized_goal_gain "
            "nested_goal_gain numerical_target_jacobian rank_goal_designs"
        ),
        "uncertis.measurement.design.metrology.joint_calibration": (
            "BudgetSplit DesignInformation DesignValue EigBudgetRow EigBudgetStudy "
            "LinearStateSpaceModel LogLogSlope MarginalPurchase NetValueSearch "
            "RankingStudy SamplingDesign SaturationPoint SharedNuisanceModel "
            "StateSpaceFisher best_sampling_times calibrated_offset_variance "
            "compare_marginal_purchase design_effective_variance design_information "
            "design_ranking_probability eig_budget_study evaluate_design_value "
            "lagged_modal_information lagged_modal_information_spectral log_log_slope "
            "normal_preposterior_evsi observation_covariance optimal_budget_split "
            "optimal_net_value_design repeats_for_information_fraction response_matrix "
            "sampling_loss sensor_gain state_space_fisher_information "
            "state_space_negative_log_likelihood with_first_order_sensor"
        ),
        "uncertis.measurement.design.metrology.model_discrimination": (
            "DiscriminationDesign DiscriminationModel DiscriminationScore "
            "PredictiveLaw QuantizedDiscrimination SelectionEstimate TCriterion "
            "best_discriminating_design constant_shift_divergence discrimination_score "
            "gaussian_selection_probability predictive_law quantized_discrimination "
            "simulate_correct_selection t_criterion"
        ),
        "uncertis.measurement.design.metrology.nonlinear_gain": (
            "LevelChangeoverCosts NonlinearGainEstimate RampCost best_level_run_order "
            "correlated_noise_covariance exact_correlated_design_gain "
            "gaussian_information_gain_general_noise laplace_correlated_gain "
            "level_run_order_cost linearized_correlated_gain nested_correlated_gain"
        ),
        "uncertis.measurement.design.metrology.tail_gain": (
            "NonlinearExchangeResult NonlinearForwardProblem TailDesignResult "
            "TailEventGain TailGainEstimate best_tail_event_design "
            "enumerate_nonlinear_design local_design_criterion nested_tail_event_gain "
            "nonlinear_exchange_design pseudo_bayesian_design_criterion "
            "tail_event_information_gain"
        ),
        "uncertis.measurement.design.metrology.unknown_covariance": (
            "WishartGainEstimate WishartNoiseGain independent_prior_noise_gain "
            "matrix_t_log_density nested_wishart_noise_gain "
            "wishart_excess_leading_term wishart_noise_information_gain"
        ),
        "uncertis.measurement.design.metrology.unknown_scale": (
            "RankedScaleDesign UnknownScaleGain UnknownScaleGainEstimate "
            "WholePlotCostReport WholePlotCosts WholePlotDesignResult "
            "best_whole_plot_order enumerate_whole_plot_design multivariate_t_entropy "
            "nested_unknown_scale_gain rank_unknown_scale_designs "
            "unknown_scale_gain_quadrature unknown_scale_information_gain "
            "whole_plot_exchange_design whole_plot_order_cost"
        ),
        "uncertis.measurement.design.metrology.variance_reduction": (
            "ControlVariateMean GainIntegrand ImportanceSamplingMean "
            "NormalMeanEstimate OptimalControlVariate ReductionErrorRow "
            "ReductionErrorStudy control_variate_normal_mean gain_integrand "
            "importance_sampling_normal_mean optimal_control_variate plain_normal_mean "
            "randomized_qmc_normal_mean reduction_error_study"
        ),
        "uncertis.measurement.design.optimal.classical": (
            "ApproximateDesign Basis EquivalenceCheck ExactDesign ExchangeResult "
            "LocalLinearization OptimalDesignResult d_efficiency d_optimal_design "
            "design_criterion efficient_rounding equivalence_check "
            "exchange_exact_design information_matrix polynomial_basis "
            "standardized_variances"
        ),
        "uncertis.measurement.design.optimal.goal_sensors": (
            "GoalSensorDesignResult greedy_goal_sensor_design"
        ),
        "uncertis.measurement.design.optimal.heat_flux_sensors": (
            "IHCPDepthStudyRow IHCPDesignEvaluation IHCPDesignProblem "
            "IHCPFrequencyProfile IHCPGreedyGap IHCPMonteCarloCheck "
            "IHCPSecondSensorValue IHCPSensorCandidate IHCPSensorSelection "
            "build_ihcp_design_problem ihcp_design_criteria ihcp_problem_with"
        ),
        "uncertis.measurement.design.optimal.linear": (
            "LinearDesignCriteria LinearExhaustiveResult LinearGreedyResult "
            "exhaustive_linear_design greedy_linear_design linear_design_criteria"
        ),
        "uncertis.measurement.design.optimal.linear_robust": (
            "DesignScenario OperatorACriterion OperatorDCriterion OperatorGreedyResult "
            "RobustDesignResult SequentialDesignResult greedy_operator_a_design "
            "jacobian_scenarios operator_a_criterion operator_d_criterion "
            "robust_linear_design sequential_linear_design"
        ),
        "uncertis.measurement.design.power.assurance": (
            "AssuranceSampleSize CriterionMonteCarlo NormalMeanPriors "
            "assurance_sample_size decision_loss_assurance decision_loss_sample_size "
            "monte_carlo_decision_loss_assurance "
            "monte_carlo_posterior_probability_assurance "
            "monte_carlo_unknown_variance_width_assurance "
            "posterior_probability_assurance posterior_probability_sample_size "
            "unknown_variance_width_assurance unknown_variance_width_sample_size "
            "width_assurance width_sample_size"
        ),
        "uncertis.measurement.design.power.mixed_cluster_response": (
            "ClusterResponsePowerRun ClusterSummaryMoments "
            "cluster_summary_distribution cluster_summary_moments "
            "cluster_summary_power gaussian_limit_power "
            "simulate_cluster_response_power"
        ),
        "uncertis.measurement.design.power.mixed_informative_dropout": (
            "InformativeDropout InformativeDropoutRun RetainedSize "
            "expected_retained_size observation_probabilities "
            "simulate_informative_dropout_power"
        ),
        "uncertis.measurement.design.power.mixed_random_slope": (
            "ArmVariance random_slope_contrast_variance random_slope_information "
            "random_slope_known_variance_power simulate_random_slope_power"
        ),
        "uncertis.measurement.design.power.mixed_unbalanced": (
            "MarDropout UnbalancedPowerRun simulate_unbalanced_mixed_power "
            "unbalanced_contrast_variance unbalanced_known_variance_power"
        ),
        "uncertis.measurement.design.power.report": (
            "PlanningAssumption PlanningReport PlanningResult build_planning_report "
            "result_from_simulation"
        ),
        "uncertis.measurement.design.power.sample_size": (
            "AnovaPower GroupSequentialDesign PrecisionPlan ProportionSampleSize "
            "ShiftSampleSize anova_power design_effect effective_sample_size "
            "exact_binomial_power group_sequential_boundaries noncentral_f_sf "
            "normal_assurance proportion_sample_size sequential_crossing_probability "
            "shared_bias_sample_size shift_sample_size tost_power"
        ),
        "uncertis.measurement.design.power.spending_cost": (
            "AlphaSpendingDesign CostFrontierPoint CostOptimum CostPoint "
            "SimulatedPower alpha_spending_boundaries cluster_mean_variance "
            "cluster_treatment_power cost_by_replicates cost_precision_frontier "
            "obrien_fleming_spending optimal_cost_allocation optimal_replicates "
            "pocock_spending simulate_cluster_treatment_power "
            "simulate_variance_component_power variance_component_power"
        ),
        "uncertis.measurement.design.sequential.betting": (
            "BettingSequence empirical_bernstein_bets "
            "empirical_bernstein_confidence_sequence "
            "empirical_bernstein_log_supermartingale gaussian_t_confidence_sequence "
            "gaussian_t_log_e_process gaussian_t_tuned_radius_factor "
            "gaussian_t_tuning_scale hedged_capital_confidence_sequence "
            "hedged_capital_log_process hoeffding_bets hoeffding_confidence_sequence"
        ),
        "uncertis.measurement.design.sequential.betting_protocol": (
            "BettingPlan attach_betting_plan betting_plan betting_plan_of "
            "run_betting_plan"
        ),
        "uncertis.measurement.design.sequential.betting_rebalanced": (
            "srp_confidence_sequence srp_grid_log_capital srp_log_capital "
            "srp_log_capital_from_rule srp_weights"
        ),
        "uncertis.measurement.design.sequential.betting_variants": (
            "BetSpec ConBoRun appendix_b_bets appendix_b_confidence_sequence "
            "appendix_b_log_capital conbo_confidence_sequence conbo_log_capital "
            "dkelly_log_capital gkelly_log_capital hgkelly_log_capital lbow_bet "
            "lbow_hindsight_bet lbow_log_lower_bound"
        ),
        "uncertis.measurement.design.sequential.betting_without_replacement": (
            "agrapa_bet grapa_bet wor_bets wor_conditional_mean "
            "wor_confidence_sequence wor_hedged_confidence_sequence "
            "wor_hedged_log_capital wor_log_capital wor_log_capital_from_bets"
        ),
        "uncertis.measurement.design.sequential.confidence_sequences": (
            "EProcess EProcessTypeIError MixtureDesignPrior MonteCarloAssurance "
            "SequentialPlan StudentTDesignPrior attach_sequential_plan "
            "mixture_assurance monte_carlo_assurance normal_mean_e_process "
            "normal_mixture_log_e_value sequential_plan sequential_plan_of "
            "simulate_e_process_type_i_error"
        ),
        "uncertis.measurement.design.sequential.futility": (
            "ConfidenceSequence ConfidenceSequenceCoverage DropoutPower FutilityDesign "
            "OperatingCharacteristics anova_power_with_dropout "
            "cluster_power_with_dropout confidence_sequence_horizon_miscoverage "
            "futility_boundaries group_sequential_operating_characteristics "
            "normal_mixture_confidence_sequence normal_mixture_radius "
            "simulate_confidence_sequence_coverage tune_prior_count"
        ),
        "uncertis.measurement.design.sequential.stopping": (
            "SequentialStoppingResult sequential_bounded_mean"
        ),
        "uncertis.measurement.design.sequential.wald": (
            "BinomialSequentialPlan FutilityPlan NormalSequentialPlan PlanRow "
            "SequentialDecision SequentialOutcome WaldApproximation "
            "binomial_sequential_decide binomial_sequential_exact "
            "binomial_sequential_plan binomial_wald_approximation conditional_power "
            "conditional_power_futility_boundaries normal_sequential_decide "
            "normal_sequential_exact normal_sequential_plan normal_wald_approximation "
            "one_sided_futility_plan sequential_plan_table"
        ),
        "uncertis.measurement.design.split_plot.ai_criteria": (
            "SplitPlotCriterionResult SplitSplitPlotFit ThreeStratumMeanSquares "
            "balanced_three_stratum_mean_squares model_term_exponents "
            "region_moment_matrix split_plot_a_criterion split_plot_criterion_exchange "
            "split_plot_i_criterion split_split_plot_d_criterion split_split_plot_gls "
            "split_split_plot_information"
        ),
        "uncertis.measurement.design.split_plot.d_optimal": (
            "SplitPlotExchangeResult split_plot_coordinate_exchange "
            "split_plot_d_criterion split_plot_information split_plot_model_matrix"
        ),
        "uncertis.measurement.design.split_plot.egc_criteria": (
            "SplitPlotGResult SplitSplitPlotExchangeResult region_grid "
            "split_plot_c_criterion split_plot_e_criterion split_plot_g_criterion "
            "split_split_plot_exchange"
        ),
        "uncertis.measurement.design.split_plot.egc_exchange": (
            "SplitPlotEGCResult SplitPlotGMaximum split_plot_egc_exchange "
            "split_plot_egc_improve split_plot_g_maximum"
        ),
        "uncertis.measurement.design.split_plot.layout": (
            "SplitPlotAnalysis SplitPlotEffect SplitPlotPlan analyze_split_plot "
            "randomized_split_plot split_plot_randomization_test split_plot_reml"
        ),
        "uncertis.measurement.design.universal_inference.gamma_negative_binomial": (
            "GammaNbStudy gamma_rate_e_process gamma_rate_log_e_process "
            "gamma_rate_log_numerator negative_binomial_e_process "
            "negative_binomial_log_e_process negative_binomial_log_numerator "
            "simulate_gamma_nb_study"
        ),
        "uncertis.measurement.design.universal_inference.normal_mean": (
            "UniversalTProcess UniversalTStudy predictable_normal_estimates "
            "simulate_universal_t_study universal_t_confidence_sequence "
            "universal_t_e_process universal_t_log_e_process universal_t_log_numerator"
        ),
        "uncertis.measurement.design.universal_inference.one_sided": (
            "BernoulliExactCrossing OneSidedStudy UniversalProcess bernoulli_e_process "
            "bernoulli_exact_crossing bernoulli_log_e_process bernoulli_log_numerator "
            "one_sided_t_e_process one_sided_t_log_e_process simulate_bernoulli_study "
            "simulate_one_sided_t_study"
        ),
        "uncertis.measurement.design.universal_inference.rates": (
            "PoissonExactCrossing RateConfidenceSequence RateCoverageStudy RateStudy "
            "exponential_e_process exponential_log_e_process exponential_log_numerator "
            "poisson_e_process poisson_exact_crossing poisson_log_e_process "
            "poisson_log_numerator rate_confidence_sequence rate_log_grid "
            "simulate_rate_coverage simulate_rate_study"
        ),
    },
    "uncertis.methodlab": {
        "uncertis.methodlab.certify": (
            "CheckResult InvarianceResult MethodCard VERDICTS VarianceStability "
            "check_convergence_rate check_coverage check_efficiency_gain "
            "check_invariance check_unbiasedness check_variance "
            "check_variance_stability interval_verdict method_card"
        ),
        "uncertis.methodlab.combinators": (
            "InfluenceAnalysis LevelDistribution LinearCombination OneStepEstimate "
            "TruncationDesign antithetic_estimator best_linear_unbiased_weights "
            "bootstrap_bias_corrected combine_unbiased control_variate_estimator "
            "coupled_sum_estimator empirical_influence extrapolated_estimator "
            "extrapolation_weights finite_levels geometric_levels "
            "jackknife_bias_corrected one_step_estimator optimal_level_probabilities "
            "pilot_covariance single_term_estimator sum_of_estimators "
            "thinned_estimator truncation_design"
        ),
        "uncertis.methodlab.estimators": (
            "Draw Estimator ReplicateSummary estimator_from_function sample_mean "
            "summarize summarize_draws"
        ),
        "uncertis.methodlab.racing": (
            "EfficiencyRanking HalvingResult HalvingRound SequentialComparison "
            "compare_sequentially rank_by_efficiency sequential_halving"
        ),
        "uncertis.methodlab.simulation_study": (
            "DataGeneratingMechanism MEASURES Method MethodOutput "
            "PairedComparisonWarning Performance PrecisionComparison "
            "SimulationStudyResult StudyProtocol performance_measures "
            "repetitions_for_standard_error run_simulation_study"
        ),
    },
    "uncertis.numerics": {
        "uncertis.numerics.autodiff.cache": (
            "CacheStatistics EvaluationContext EvaluationKey EvaluationRecord "
            "StaleEvaluationError ThreadOwnershipError point_bytes"
        ),
        "uncertis.numerics.autodiff.capabilities": (
            "CAPABILITIES CapabilityCheck CapabilityError ProductEvaluation "
            "ProductPairCheck ProductProvider SECOND_APPROXIMATED SECOND_EXACT "
            "SECOND_UNAVAILABLE autodiff_provider dot_test finite_difference_provider "
            "symmetry_test"
        ),
        "uncertis.numerics.autodiff.forward": (
            "AutodiffUnsupportedError Dual LostDerivativeError admath derivative "
            "gradient hessian jacobian value_and_gradient value_gradient_and_hessian"
        ),
        "uncertis.numerics.autodiff.graph": "Program trace_program",
        "uncertis.numerics.autodiff.networks": "ACTIVATIONS MLP",
        "uncertis.numerics.autodiff.oracle": "GRADIENT_OPTIONS GradientEvaluator",
        "uncertis.numerics.autodiff.products": (
            "DerivativeProduct jacobian_vector_product strict_kinks value_and_hvp "
            "value_and_vjp"
        ),
        "uncertis.numerics.autodiff.recording": (
            "RecordedFunction RecordingError RecordingReport recorded"
        ),
        "uncertis.numerics.autodiff.reverse": (
            "NonDifferentiableError ReverseVariable hessian_vector_product "
            "reverse_gradient reverse_hessian reverse_jacobian "
            "reverse_value_and_gradient reverse_value_gradient_and_hessian "
            "vector_jacobian_product"
        ),
        "uncertis.numerics.autodiff.sparse.coloring": (
            "acyclic_coloring column_coloring star_coloring"
        ),
        "uncertis.numerics.autodiff.sparse.compression": (
            "sparse_hessian sparse_jacobian"
        ),
        "uncertis.numerics.autodiff.sparse.detection": (
            "hessian_sparsity jacobian_sparsity"
        ),
        "uncertis.numerics.autodiff.sparse.pattern": "SparsityPattern",
        "uncertis.numerics.autodiff.substitution": "with_admath",
        "uncertis.numerics.benchmark.profiles": (
            "DataProfile PerformanceProfile data_profile first_converged_evaluation "
            "performance_profile performance_ratios"
        ),
        "uncertis.numerics.benchmark.reference": (
            "ReferenceComparison compare_to_reference exact_regularized_beta "
            "reference_erf reference_erfc reference_exp reference_log "
            "reference_log_gamma reference_normal_cdf reference_normal_quantile "
            "reference_pi reference_regularized_beta reference_regularized_gamma_p "
            "reference_regularized_gamma_q ulp_error"
        ),
        "uncertis.numerics.checked": "CheckedLinearSolve solve_linear_checked",
        "uncertis.numerics.differential_algebra.complex_series": (
            "ComplexSeries complex_expansion"
        ),
        "uncertis.numerics.differential_algebra.flow": "FlowExpansion flow_expansion",
        "uncertis.numerics.differential_algebra.maps": "TaylorMap taylor_expand",
        "uncertis.numerics.differential_algebra.moments": "gaussian_moments_of_map",
        "uncertis.numerics.differential_algebra.monomials": (
            "MonomialBasis monomial_basis"
        ),
        "uncertis.numerics.differential_algebra.series": (
            "TruncatedSeries series_variables"
        ),
        "uncertis.numerics.evidence": (
            "ERROR_KINDS EVIDENCE_SCHEMA_VERSION EVIDENCE_STATUSES NumericalEvidence "
            "PrecisionStep"
        ),
        "uncertis.numerics.gradient_provider": (
            "ApproximateGradientError EvaluatorGradientProvider ExactOnlyProvider "
            "GRADIENT_METHODS GradientComparison GradientProvider GradientResult "
            "ProductGradientProvider Rk4AdjointProvider Rk4EventAdjointProvider "
            "Rk4EventResetAdjointProvider compare_gradients"
        ),
        "uncertis.numerics.implicit.kkt": (
            "ACTIVE_SET_TOLERANCE ActiveSetClassification ApproximateBilevelResult "
            "BilevelObjective BilevelResult CONDITION_METHOD DotTestResult "
            "FINITE_DIFFERENCE_STEPS FiniteDifferenceRow FiniteDifferenceStudy "
            "ImplicitSolutionMap InnerSolution KKTPoint KKTSolutionMap "
            "KKT_RECORD_TOLERANCE KKT_SOLUTION_FLOOR OPERATOR_CONDITION_METHOD "
            "OPERATOR_NOT_ESTABLISHED OPERATOR_SINGULAR_WITNESS "
            "OPERATOR_SOLUTION_TOLERANCE OperatorDerivativeCertificate "
            "OperatorKKTProblem OperatorSolutionMap ParametricKKTProblem "
            "REGULARIZED_LABEL RegularizedAdjoint RegularizedDerivativeCertificate "
            "RegularizedKKTMap RegularizedTangent SOLUTION_DERIVATIVE_TOLERANCE "
            "SolutionAdjoint SolutionDerivativeCertificate "
            "SolutionDerivativeInputError SolutionTangent classify_active_set "
            "finite_difference_study kkt_solution_map operator_kkt_solution_map "
            "operator_problem_from_dense regularized_kkt_solution_map"
        ),
        "uncertis.numerics.implicit.nlp_adapter": (
            "AdapterCounts BatchedAdjoints BatchedTangents NLPBlockLike NLPGateReport "
            "NLPGoal NLPProblemLike NLPResultLike NLPSolutionAdjoint NLPSolutionMap "
            "NLPSolutionTangent NLP_KKT_THRESHOLD NLP_MARGIN_TOLERANCE "
            "NLP_SIGN_TOLERANCE ParameterDerivativeCheck ParametricNLP PrimalJacobian "
            "ResolveCheck ScaledKKTRecord check_parameter_derivatives nlp_solution_map "
            "resolve_check"
        ),
        "uncertis.numerics.implicit.scaling": "ConstraintScaling VariableScaling",
        "uncertis.numerics.implicit.tangent_adjoint": (
            "IMPLICIT_RESIDUAL_TOLERANCE IMPLICIT_TOLERANCE IMPLICIT_U_FLOOR "
            "ImplicitAdjoint ImplicitCertificate ImplicitDerivativeError "
            "ImplicitTangent PrimalNotConvergedError SingularSystemError "
            "linear_implicit_adjoint linear_implicit_tangent residual_implicit_adjoint "
            "residual_implicit_tangent"
        ),
        "uncertis.numerics.ode.adjoint": "AdjointGradient rk4_adjoint_gradient",
        "uncertis.numerics.ode.ensemble": "EnsembleSolution integrate_ensemble",
        "uncertis.numerics.ode.event_adjoint": (
            "EventAdjointGradient rk4_event_adjoint_gradient"
        ),
        "uncertis.numerics.ode.event_reset": (
            "EventResetAdjointGradient EventResetError EventResetSensitivity "
            "rk4_event_reset_adjoint_gradient rk4_event_reset_sensitivity"
        ),
        "uncertis.numerics.ode.event_sensitivity": (
            "EventNotFoundError EventSensitivity FixedTimeSensitivity "
            "NonTransversalEventError UnresolvedEventError rk4_event_sensitivity "
            "rk4_state_sensitivity"
        ),
        "uncertis.numerics.ode.fixed_step": (
            "EVENT_LOCATIONS EventSolution FixedStepTrajectory METHOD_ORDERS "
            "ODE_METHODS integrate_fixed_step integrate_to_event"
        ),
        "uncertis.numerics.ode.stiff": (
            "FoundEvent StiffEvent StiffSolution consistent_start integrate_stiff"
        ),
        "uncertis.numerics.ode.taylor_series": (
            "SectionCrossing TaylorFlow TaylorSolution TaylorStep "
            "polynomial_roots_on_unit"
        ),
        "uncertis.numerics.quadrature.composite": (
            "QuadratureResult composite_simpson composite_trapezoid"
        ),
        "uncertis.numerics.quadrature.double_exponential": "DEQuadrature tanh_sinh",
        "uncertis.numerics.quadrature.gauss": "normal_gauss_rule uniform_gauss_rule",
        "uncertis.numerics.quadrature.gauss_kronrod": "gauss_kronrod",
        "uncertis.numerics.quadrature.integration": "integrate",
        "uncertis.numerics.quadrature.result": "IntegrationResult",
        "uncertis.numerics.quadrature.transforms": (
            "exp_sinh sinh_sinh tanh_sinh_interval"
        ),
        "uncertis.numerics.special.polygamma": (
            "EULER_GAMMA digamma log_minus_digamma polygamma trigamma"
        ),
    },
    "uncertis.numerics.approximation": {
        "uncertis.numerics.approximation.boundary_value": (
            "BoundaryValueSolution solve_boundary_value_problem"
        ),
        "uncertis.numerics.approximation.chebyshev": (
            "ApproximationError ChebyshevSeries approximate"
        ),
    },
    "uncertis.numerics.autodiff.sparse": {
        "uncertis.numerics.autodiff.sparse.coloring": (
            "Coloring ORDERINGS acyclic_coloring column_coloring greedy_coloring "
            "is_acyclic_coloring is_column_partition is_proper_coloring "
            "is_star_coloring row_coloring star_coloring static_order"
        ),
        "uncertis.numerics.autodiff.sparse.compression": (
            "CHECKS CompressionPlan HESSIAN_METHODS JACOBIAN_METHODS SparseHessian "
            "SparseJacobian plan_jacobian recover_hessian_direct "
            "recover_hessian_substitution recover_jacobian seed_matrix sparse_hessian "
            "sparse_jacobian"
        ),
        "uncertis.numerics.autodiff.sparse.detection": (
            "DependencyTracer DetectedSparsity hessian_sparsity jacobian_sparsity"
        ),
        "uncertis.numerics.autodiff.sparse.pattern": "Graph SparsityPattern",
    },
    "uncertis.numerics.differential_algebra": {
        "uncertis.numerics.differential_algebra.complex_series": (
            "ComplexSeries complex_expansion"
        ),
        "uncertis.numerics.differential_algebra.flow": (
            "FLOW_METHODS FLOW_METHOD_ORDERS FlowExpansion FlowRefinement "
            "flow_expansion flow_step_halving"
        ),
        "uncertis.numerics.differential_algebra.maps": "TaylorMap taylor_expand",
        "uncertis.numerics.differential_algebra.moments": (
            "PolynomialMoments gaussian_moments_of_map gaussian_monomial_moments"
        ),
        "uncertis.numerics.differential_algebra.monomials": (
            "DEFAULT_MAX_COEFFICIENTS MonomialBasis SeriesSizeError coefficient_count "
            "monomial_basis product_term_count"
        ),
        "uncertis.numerics.differential_algebra.series": (
            "Coefficient TruncatedSeries series_variables"
        ),
    },
    "uncertis.numerics.fractional": {
        "uncertis.numerics.fractional.derivatives": (
            "SampledDerivative fractional_derivative fractional_integral "
            "sampled_derivative"
        ),
        "uncertis.numerics.fractional.equations": "FractionalSolution solve_fractional",
        "uncertis.numerics.fractional.mittag_leffler": "mittag_leffler",
    },
    "uncertis.numerics.geometry": {
        "uncertis.numerics.geometry.charts": (
            "Chart CoordinateMap cartesian cylindrical_map polar_map spherical_map"
        ),
        "uncertis.numerics.geometry.connections": "Connection holonomy_angles",
        "uncertis.numerics.geometry.curves": (
            "Curve CurveFrame ShapedCurve curve_from_curvatures"
        ),
        "uncertis.numerics.geometry.fields": (
            "TensorField lie_bracket lie_derivative pullback scalar_field vector_field"
        ),
        "uncertis.numerics.geometry.forms": "DifferentialForm FormIntegral",
        "uncertis.numerics.geometry.geodesics": "Geodesic GeodesicFlow GeodesicSegment",
        "uncertis.numerics.geometry.jacobi": "ConjugatePoint GeodesicSpread",
        "uncertis.numerics.geometry.metrics": "ConnectionCoefficients Metric",
        "uncertis.numerics.geometry.submanifolds": "Shape Submanifold level_set_shape",
        "uncertis.numerics.geometry.tensors": "Tensor tensor",
    },
    "uncertis.numerics.integral_equations": {
        "uncertis.numerics.integral_equations.kernels": "EnclosedSolution SmoothKernel",
        "uncertis.numerics.integral_equations.memory": "MemoryKernel",
        "uncertis.numerics.integral_equations.sampled": "SampledKernel SampledSolution",
        "uncertis.numerics.integral_equations.volterra": "solve_volterra",
    },
    "uncertis.numerics.lie": {
        "uncertis.numerics.lie.algebra": "LieAlgebra generated_algebra",
        "uncertis.numerics.lie.curves": (
            "CurvePoint GroupSpline HermiteSpline interpolate interpolating_spline"
        ),
        "uncertis.numerics.lie.families": "named_algebra",
        "uncertis.numerics.lie.groups": (
            "CutLocusError DirectProduct GroupElement LieGroup PlanarMotions Rotations "
            "SE2 SE23 SE3 SO2 SO3 SpatialMotions Translations"
        ),
        "uncertis.numerics.lie.harmonic": (
            "RotationFunction representation_generators rotation_representation"
        ),
        "uncertis.numerics.lie.means": "GroupMean intrinsic_mean intrinsic_median",
        "uncertis.numerics.lie.roots": (
            "Classification RootSystem cartan_subalgebra classify familiar_name "
            "root_system"
        ),
        "uncertis.numerics.lie.series": (
            "LieSeries SeriesValue SplittingError baker_campbell_hausdorff "
            "bracket_bound group_law logarithm_of_product product_series "
            "splitting_error zassenhaus"
        ),
    },
    "uncertis.numerics.linalg": {
        "uncertis.numerics.linalg.amg": (
            "AMGLevel AMGPreconditioner AMGSetupCost amg_aggregate "
            "amg_strength_of_connection smoothed_aggregation_amg"
        ),
        "uncertis.numerics.linalg.backend": (
            "CholeskyFactorization DenseBackend NumPyBackend PythonBackend "
            "ReusableCholeskyFactorization SymmetryGuardedBackend "
            "WhiteningCholeskyFactorization available_backends get_backend set_backend "
            "use_backend"
        ),
        "uncertis.numerics.linalg.banded": "DominantFactor",
        "uncertis.numerics.linalg.covariance_like": (
            "CovarianceFactorView DenseMatrixCovariance LowRankPlusDiagonalCovariance "
            "as_covariance_like"
        ),
        "uncertis.numerics.linalg.covariance_operators": (
            "BlockDiagonalCovariance DenseCovariance DiagonalCovariance "
            "ScaledIdentityCovariance is_covariance_factor"
        ),
        "uncertis.numerics.linalg.covariance_preconditioner": (
            "KrylovResultWithBackwardError PriorPreconditionedMisfit "
            "PriorPreconditionedSolve PriorPreconditioner SplitPriorPreconditioning "
            "attach_backward_error prior_preconditioned_misfit prior_preconditioner "
            "solve_prior_preconditioned split_prior_preconditioning"
        ),
        "uncertis.numerics.linalg.deflated_trace": (
            "DeflatedTraceEstimate deflated_hutchinson_trace"
        ),
        "uncertis.numerics.linalg.dense": (
            "Matrix ScaledResidual Vector add as_matrix as_vector check_symmetric "
            "cholesky cholesky_of_covariance cholesky_semidefinite cholesky_solve "
            "cholesky_solve_many determinant dot identity inverse_spd "
            "log_abs_determinant log_det_spd lu_solve lu_solve_many matmul matvec norm "
            "outer quadratic_form sandwich scale_matrix scaled_residual solve_lower "
            "solve_lower_many solve_spd solve_upper solve_upper_many symmetric_eigen "
            "symmetrize transpose"
        ),
        "uncertis.numerics.linalg.gmres": "GMRESResult gmres",
        "uncertis.numerics.linalg.incomplete_factorization": (
            "IC0Preconditioner ILU0Preconditioner IncompleteFactorizationError "
            "IncompleteSetupCost PreconditionerStudyRow SSORPreconditioner "
            "ShiftAttempt declared_property ic0 ilu0 preconditioned_cg "
            "preconditioned_gmres preconditioned_minres preconditioner_study "
            "sparse_convection_diffusion_2d ssor"
        ),
        "uncertis.numerics.linalg.kkt": (
            "ConstraintAnalysis IndefiniteSolve SaddlePointOperator SaddleSolveResult "
            "SchurComplementOperator SymmetricIndefiniteFactorization "
            "analyze_equality_constraints assemble_kkt_matrix dense_schur_complement "
            "solve_saddle_point_minres solve_symmetric_indefinite "
            "symmetric_indefinite_factorization"
        ),
        "uncertis.numerics.linalg.krylov": (
            "BackwardErrorEstimate KrylovResult LanczosResult "
            "PreconditionedKrylovResult RandomizedSVD SpectralNormEstimate "
            "TraceEstimate cgls conjugate_gradient hutchinson_trace lanczos_eigenpairs "
            "lsmr lsqr normwise_backward_error power_iteration randomized_svd"
        ),
        "uncertis.numerics.linalg.lyapunov": (
            "discretize_linear_sde lyapunov_residual matrix_exponential "
            "solve_continuous_lyapunov stationary_covariance"
        ),
        "uncertis.numerics.linalg.minres": "check_operator_symmetry minres",
        "uncertis.numerics.linalg.minres_qlp": "MinresQlpResult minres_qlp",
        "uncertis.numerics.linalg.nonsymmetric": (
            "balance eigen_nonsymmetric eigenvalues_nonsymmetric"
        ),
        "uncertis.numerics.linalg.operators": (
            "AdjointTestResult BlockDiagonalOperator CallbackOperator ComposedOperator "
            "Convolution1DOperator CountingOperator DenseOperator DiagonalOperator "
            "FirstDifferenceOperator GridGradientOperator HStackOperator "
            "IdentityOperator LinearOperator OperatorBase OperatorCounts "
            "PermutationOperator ScaledOperator SelectionOperator SumOperator "
            "SymmetricPositiveDefinite TransposedOperator VStackOperator ZeroOperator "
            "adjoint_test apply apply_transpose materialize require_operator "
            "weighted_adjoint"
        ),
        "uncertis.numerics.linalg.preconditioners": (
            "BlockJacobiPreconditioner IdentityPreconditioner JacobiPreconditioner "
            "PreconditionerSetupCost block_jacobi_preconditioner "
            "identity_preconditioner jacobi_preconditioner"
        ),
        "uncertis.numerics.linalg.qr": (
            "DEFAULT_RANK_TOLERANCE HouseholderQR householder_qr"
        ),
        "uncertis.numerics.linalg.semiseparable": (
            "SemiseparableLDL SymmetricSemiseparable"
        ),
        "uncertis.numerics.linalg.sparse": (
            "BarStiffness COOBuilder CSCMatrix CSRMatrix SparseSymmetryReport "
            "assemble_bar_stiffness from_dense from_triplets sparse_add "
            "sparse_diagonal sparse_from_diagonal sparse_identity sparse_kron "
            "sparse_poisson_1d sparse_poisson_2d sparse_symmetry_report to_csc to_csr"
        ),
        "uncertis.numerics.linalg.sparse_factorization": (
            "SparseCholeskyFactorization SparseFactorizationError "
            "SparseLDLFactorization SymbolicFactorization elimination_tree "
            "matrix_bandwidth minimum_degree_ordering reverse_cuthill_mckee "
            "sparse_cholesky sparse_ldl_quasidefinite symbolic_cholesky"
        ),
        "uncertis.numerics.linalg.sparse_lu": (
            "ScipySolve SparseLUFactorization from_scipy_sparse scipy_available "
            "scipy_splu_solve sparse_lu_factor structural_rank to_scipy_csr"
        ),
        "uncertis.numerics.linalg.stochastic_quadrature": (
            "LogDetEstimate stochastic_lanczos_logdet"
        ),
        "uncertis.numerics.linalg.svd": (
            "DEFAULT_JACOBI_TOLERANCE SingularValueDecomposition numerical_rank "
            "pseudo_inverse singular_value_decomposition"
        ),
    },
    "uncertis.numerics.matrix_equations": {
        "uncertis.numerics.matrix_equations.coercivity": "decay_rate",
        "uncertis.numerics.matrix_equations.dense": (
            "MatrixSolution StableForm lyapunov_factor solve_stein solve_sylvester"
        ),
        "uncertis.numerics.matrix_equations.low_rank": (
            "LowRankSolution low_rank_lyapunov low_rank_riccati"
        ),
        "uncertis.numerics.matrix_equations.shifted": "ShiftedSystem",
    },
    "uncertis.numerics.optimize": {
        "uncertis.numerics.optimize.constrained.filter_line_search": (
            "FeasibilityFilter FilterNLPResult FilterOptions FilterStatistics "
            "RestorationOutcome restore_feasibility"
        ),
        "uncertis.numerics.optimize.constrained.interior_point": (
            "InteriorPointResult SecondOrderStatistics VariableScalingReport "
            "minimize_interior_point"
        ),
        "uncertis.numerics.optimize.constrained.interior_point_sparse": (
            "SparseConstraintBlock SparseInteriorPointResult SparseNonlinearProblem "
            "StepSolveRecord minimize_interior_point_sparse"
        ),
        "uncertis.numerics.optimize.constrained.nlp": (
            "BarrierRecord ConstraintBlock DerivativeCheck EvaluationCounts "
            "InfeasibilityCertificate NLPDiagnostics NLPEvaluationError NLPKKTResidual "
            "NLPResult NonlinearProblem check_problem_derivatives nlp_kkt_residual"
        ),
        "uncertis.numerics.optimize.constrained.sqp": (
            "SQPRecord SQPResult minimize_sqp"
        ),
        "uncertis.numerics.optimize.convex.cones": (
            "Cone matrix_to_vector vector_to_matrix"
        ),
        "uncertis.numerics.optimize.convex.conic": (
            "ConicResult solve_conic solve_linear_program solve_semidefinite_program"
        ),
        "uncertis.numerics.optimize.convex.equality_qp": (
            "EqualityQPResult KKTResidual kkt_residual solve_equality_qp"
        ),
        "uncertis.numerics.optimize.convex.geometric": (
            "GeometricSolution OptimalDesign Posynomial PosynomialLimit "
            "minimize_posynomial positive_variables solve_geometric"
        ),
        "uncertis.numerics.optimize.convex.inequality_qp": (
            "ConvexQPResult InequalityKKTResidual QPInfeasibilityCertificate "
            "RecessionCertificate box_constraint_rows solve_convex_qp "
            "verify_infeasibility_certificate verify_recession_direction"
        ),
        "uncertis.numerics.optimize.convex.proximal": (
            "ADMMResult PDHGResult ProxMap ProximalGradientResult admm fista ista "
            "primal_dual_hybrid_gradient project_box project_l2_ball project_linf_ball "
            "project_pointwise_l2_ball prox_elastic_net prox_group_l2 prox_l1 "
            "prox_nonnegative_l1 prox_pointwise_l2 soft_threshold"
        ),
        "uncertis.numerics.optimize.evolution": "EvolutionResult evolve",
        "uncertis.numerics.optimize.finite_differences": (
            "CheckedJacobian JACOBIAN_CHECK_STATUSES central_gradient central_hessian "
            "central_jacobian checked_central_jacobian forward_gradient"
        ),
        "uncertis.numerics.optimize.integer": "IntegerSolution solve_integer_program",
        "uncertis.numerics.optimize.least_squares.checked": (
            "CheckedLeastSquares least_squares_checked"
        ),
        "uncertis.numerics.optimize.least_squares.nonlinear_least_squares": (
            "gauss_newton_covariance least_squares"
        ),
        "uncertis.numerics.optimize.least_squares.operator_least_squares": (
            "OperatorLMIteration OperatorLeastSquaresResult "
            "derivative_product_callbacks jacobian_operator operator_least_squares"
        ),
        "uncertis.numerics.optimize.manifold.embedded": (
            "EuclideanSpace HessianManifold Manifold PolarStiefel ProductManifold "
            "RetractionCheck SpecialOrthogonal3 Sphere Stiefel TransportManifold "
            "check_retraction require_manifold"
        ),
        "uncertis.numerics.optimize.manifold.first_order": (
            "GradientCheck RiemannianResult check_gradient "
            "riemannian_conjugate_gradient riemannian_hessian_eigenvalues "
            "riemannian_steepest_descent"
        ),
        "uncertis.numerics.optimize.manifold.fixed_rank": "FixedRankMatrices",
        "uncertis.numerics.optimize.manifold.grassmann": "Grassmann",
        "uncertis.numerics.optimize.manifold.lbfgs": (
            "RiemannianLBFGSResult VectorTransportCheck check_vector_transport "
            "riemannian_lbfgs"
        ),
        "uncertis.numerics.optimize.manifold.spd": "SymmetricPositiveDefinite",
        "uncertis.numerics.optimize.manifold.trust_region": (
            "RiemannianTrustRegionIteration RiemannianTrustRegionResult "
            "SecondOrderCheck check_second_order riemannian_trust_region"
        ),
        "uncertis.numerics.optimize.results": (
            "LeastSquaresResult MultiStartResult OptimizationResult RootResult"
        ),
        "uncertis.numerics.optimize.root_finding": "brent_root",
        "uncertis.numerics.optimize.settled_differences": (
            "HessianEstimate estimate_hessian settled_directional_derivative "
            "settled_gradient settled_hessian settled_jacobian "
            "settled_matrix_derivatives"
        ),
        "uncertis.numerics.optimize.several_goals": (
            "GoalFront dominated_volume front minimize_goals"
        ),
        "uncertis.numerics.optimize.sparse_derivatives": (
            "SparseDerivativeProblem SparseHessianProvider SparseJacobianProvider "
            "SparseLeastSquaresResult SparseWeightedHessianProvider "
            "sparse_derivative_problem sparse_least_squares"
        ),
        "uncertis.numerics.optimize.stochastic.adam": "AdamResult adam_minimize",
        "uncertis.numerics.optimize.stochastic.sample_average": (
            "SAAResult SAAValidationReport SampleAverageObjective SampleFailureError "
            "Scenario ScenarioProvider ScenarioSet finite_sum_objective replicated_saa "
            "solve_saa streaming_objective"
        ),
        "uncertis.numerics.optimize.stochastic.sgd": (
            "PowerDecayStep SGDResult box_gradient_mapping sgd_minimize"
        ),
        "uncertis.numerics.optimize.stochastic.variance_reduced": (
            "ConvergenceTheoremCheck TheoremHypothesis VarianceReducedResult "
            "saga_initial_quantity saga_minimize saga_theorem_check sample_ids "
            "svrg_minimize svrg_theorem_check uniform_component_objective"
        ),
        "uncertis.numerics.optimize.unconstrained.bfgs": "minimize_bfgs",
        "uncertis.numerics.optimize.unconstrained.bounds": "BoxTransform",
        "uncertis.numerics.optimize.unconstrained.box_projected": (
            "BoxKKTReport BoxResult box_kkt_report minimize_box_projected "
            "projected_gradient_residual"
        ),
        "uncertis.numerics.optimize.unconstrained.lbfgs": (
            "LBFGSResult minimize_lbfgs two_loop_direction"
        ),
        "uncertis.numerics.optimize.unconstrained.multistart": "multi_start",
        "uncertis.numerics.optimize.unconstrained.nelder_mead": "minimize_nelder_mead",
        "uncertis.numerics.optimize.unconstrained.trust_region": (
            "SteihaugResult TrustRegionIteration TrustRegionResult steihaug_cg "
            "trust_region_newton_cg"
        ),
    },
    "uncertis.numerics.optimize.polynomial": {
        "uncertis.numerics.optimize.polynomial.algebra": "Polynomial monomials",
        "uncertis.numerics.optimize.polynomial.minimum": (
            "PolynomialMinimum minimize_polynomial"
        ),
        "uncertis.numerics.optimize.polynomial.probability_bounds": (
            "ProbabilityBound bound_exceedance bound_probability"
        ),
        "uncertis.numerics.optimize.polynomial.sums_of_squares": (
            "CertificateError NonnegativityCertificate certify_nonnegative"
        ),
    },
    "uncertis.numerics.pde": {
        "uncertis.numerics.pde.goal": (
            "GoalResult GoalStep evaluate_goal solve_for_goal"
        ),
        "uncertis.numerics.pde.mesh": "SimplexMesh interval_mesh rectangle_mesh",
        "uncertis.numerics.pde.periodic": "EffectiveProperty effective_property",
        "uncertis.numerics.pde.separable": (
            "BoxProblem BoxSolution GoalEnclosure ParametricQuantity solve_box_problem"
        ),
        "uncertis.numerics.pde.weak_form": (
            "FiniteElementSolution Goal WeakForm solve_weak_form"
        ),
    },
    "uncertis.numerics.sets": {
        "uncertis.numerics.sets.combination": "SumOfImages",
        "uncertis.numerics.sets.constrained": "ConstrainedZonotope",
        "uncertis.numerics.sets.convex": "ConvexSet",
        "uncertis.numerics.sets.ellipsoid": "Ellipsoid",
        "uncertis.numerics.sets.halfspaces": "HalfSpaces",
        "uncertis.numerics.sets.relations": "Relation",
    },
    "uncertis.numerics.spectral": {
        "uncertis.numerics.spectral.actions": (
            "ExponentialAction RosenbrockSolution exponential_action "
            "exponential_rosenbrock growth_rate_bound phi_action"
        ),
        "uncertis.numerics.spectral.functions": (
            "BranchCutError FunctionCondition function_condition function_derivative "
            "matrix_function matrix_function_with_error matrix_logarithm matrix_power "
            "matrix_sign matrix_square_root"
        ),
        "uncertis.numerics.spectral.pseudospectra": (
            "NumericalRange SpectralBounds distance_to_instability h_infinity_norm "
            "kreiss_constant numerical_range power_growth pseudospectral_abscissa "
            "resolvent_norm transient_growth"
        ),
        "uncertis.numerics.spectral.schur": (
            "SchurForm eigenvalues_with_errors schur_form spectral_projector"
        ),
    },
    "uncertis.numerics.surfaces": {
        "uncertis.numerics.surfaces.distances": "SurfaceDistances surface_distances",
        "uncertis.numerics.surfaces.files": "read_surface write_surface",
        "uncertis.numerics.surfaces.flows": (
            "FlowParts circulations edge_flow flow_parts"
        ),
        "uncertis.numerics.surfaces.mesh": "TriangleSurface",
        "uncertis.numerics.surfaces.operators": (
            "SurfaceSpectrum balanced mass_matrix masses stiffness surface_gradient "
            "surface_spectrum"
        ),
    },
    "uncertis.numerics.tensor": {
        "uncertis.numerics.tensor.certified": (
            "CertifiedError certify_distance certify_kronecker_solution "
            "certify_residual certify_solution"
        ),
        "uncertis.numerics.tensor.completion": "CompletedTrain complete_train",
        "uncertis.numerics.tensor.cross": "CrossResult interpolate_tensor",
        "uncertis.numerics.tensor.decompositions": (
            "CanonicalForm TuckerForm canonical_decomposition train_decomposition "
            "tucker_decomposition"
        ),
        "uncertis.numerics.tensor.densities": "TensorDensity",
        "uncertis.numerics.tensor.density_fitting": (
            "DensityApproximation LayeredDensity LayeredMargin MarginalLaw ProductLaw "
            "SampledDensity approximate_density"
        ),
        "uncertis.numerics.tensor.derivatives": (
            "AdjointSolution Perturbation TruncationDerivative adjoint_solution "
            "contract_numbers core_direction core_gradients solution_jacobian "
            "truncation_derivative"
        ),
        "uncertis.numerics.tensor.dynamics": (
            "TrainEvolution conserving_truncation evolve_linear_train evolve_projected "
            "evolve_split evolve_train"
        ),
        "uncertis.numerics.tensor.enclosures": (
            "ModelError TrainModel ValueMoments train_model "
            "train_model_from_coefficients train_model_variables"
        ),
        "uncertis.numerics.tensor.functions": "FunctionTrain fit_function_train",
        "uncertis.numerics.tensor.hierarchical": (
            "HierarchicalForm hierarchical_decomposition"
        ),
        "uncertis.numerics.tensor.krylov": "tensor_conjugate_gradient tensor_gmres",
        "uncertis.numerics.tensor.matrix": "TensorMatrix TensorMatrixOperator",
        "uncertis.numerics.tensor.parametric": (
            "ParametricSolution ParametricSystem SystemQuantity solve_parametric_system"
        ),
        "uncertis.numerics.tensor.piecewise": "PiecewiseGrid PiecewiseLaw",
        "uncertis.numerics.tensor.quantics": (
            "QuanticsGrid interpolate_on_grid join_indices quantics_laplacian "
            "quantics_shift split_indices"
        ),
        "uncertis.numerics.tensor.separable": (
            "ExponentialSum SeparableInverse SeparableSolution exponential_sum "
            "invert_kronecker_sum"
        ),
        "uncertis.numerics.tensor.systems": (
            "IndefiniteError TensorSolution solve_tensor_system tensor_residual"
        ),
        "uncertis.numerics.tensor.tangent": (
            "TangentSpace TangentVector TrainMinimum minimize_on_trains"
        ),
        "uncertis.numerics.tensor.train": "TensorRankWarning TensorTrain Truncation",
    },
    "uncertis.numerics.topology": {
        "uncertis.numerics.topology.parts": (
            "SetPart SetParts SetShape set_parts set_shape"
        ),
        "uncertis.numerics.topology.persistence": (
            "PersistenceDiagram TopologicalFeature bottleneck_distance "
            "function_persistence grid_persistence point_persistence"
        ),
    },
    "uncertis.numerics.transforms": {
        "uncertis.numerics.transforms.circulant": (
            "CirculantCovariance CirculantOperator"
        ),
        "uncertis.numerics.transforms.convolution": (
            "CIRCULAR_METHODS CONVOLUTION_METHODS CONVOLUTION_MODES ConvolutionPlan "
            "circular_convolve circular_method convolve plan_convolution"
        ),
        "uncertis.numerics.transforms.correlation": (
            "CORRELATION_METHODS CORRELATION_NORMALIZATIONS autocorrelation "
            "autocovariance correlation_lags correlation_method cross_correlation "
            "cross_covariance"
        ),
        "uncertis.numerics.transforms.fourier": "fft ifft irfft rfft",
        "uncertis.numerics.transforms.planning": (
            "ACCURACIES BACKENDS METHODS NORMS PlanCacheInfo RealTransformPlan "
            "TransformPlan clear_plan_cache plan_cache_info plan_fft plan_rfft"
        ),
        "uncertis.numerics.transforms.toeplitz": (
            "ToeplitzOperator chan_circulant strang_circulant"
        ),
    },
    "uncertis.numerics.verified": {
        "uncertis.numerics.verified.affine": (
            "AffineForm Zonotope linear_reachable_sets"
        ),
        "uncertis.numerics.verified.chebyshev": (
            "VerifiedSeries smallest_value verified_series"
        ),
        "uncertis.numerics.verified.compiled": "CompiledEnclosure compiled_enclosure",
        "uncertis.numerics.verified.global_minimum": "CertifiedMinimum certify_minimum",
        "uncertis.numerics.verified.interval": (
            "Interval UndecidedComparisonError evaluate_enclosure"
        ),
        "uncertis.numerics.verified.matrix": (
            "VerificationError VerifiedEigenpair smallest_eigenvalue_bound "
            "verified_eigenpair verified_inverse verified_solve"
        ),
        "uncertis.numerics.verified.ode": (
            "FlowSegment FlowSet PeriodicOrbitCertificate ShootingCertificate "
            "VerifiedCrossing VerifiedFlow VerifiedFlowMap verified_crossing "
            "verified_flow verified_flow_map verify_periodic_orbit verify_shooting"
        ),
        "uncertis.numerics.verified.quadrature": "VerifiedIntegral verified_integral",
        "uncertis.numerics.verified.roots": (
            "ZeroCertificate ZeroSearch find_all_zeros verify_zero"
        ),
        "uncertis.numerics.verified.taylor_model": (
            "TaylorModel taylor_model taylor_model_variables"
        ),
    },
    "uncertis.stats.causal": {
        "uncertis.stats.causal.difference_in_differences": (
            "AggregatedEffect DifferenceInDifferencesResult GroupTimeEffect "
            "GroupTimeEffects did_two_by_two group_time_effects panel_from_long"
        ),
        "uncertis.stats.causal.discrete": (
            "AdjustmentComparison DiscreteCausalModel JointTable backdoor_adjustment "
            "compare_naive_and_adjusted frontdoor_adjustment"
        ),
        "uncertis.stats.causal.double_ml": (
            "DoubleMLResult dml_average_treatment_effect dml_partially_linear "
            "knn_learner linear_learner logistic_learner ridge_learner"
        ),
        "uncertis.stats.causal.effects": (
            "BalanceTable CovariateBalance EffectEstimate PositivityWarning "
            "PropensityModel bootstrap_effect estimate_aipw estimate_ipw "
            "estimate_regression_adjustment fit_propensity_scores "
            "standardized_mean_differences"
        ),
        "uncertis.stats.causal.graphs": (
            "CausalGraph CyclicGraphError minimal_adjustment_sets satisfies_backdoor "
            "satisfies_frontdoor"
        ),
        "uncertis.stats.causal.instrumental": (
            "InstrumentalVariablesResult two_stage_least_squares"
        ),
        "uncertis.stats.causal.omitted_variable_bias": (
            "ConfounderAdjustment SensitivityStatistics adjust_for_confounder "
            "omitted_variable_bias partial_r2 robustness_value sensitivity_statistics"
        ),
        "uncertis.stats.causal.sensitivity": (
            "EValue confounding_bias_factor e_value risk_ratio_from_odds_ratio "
            "risk_ratio_from_standardized_difference"
        ),
        "uncertis.stats.causal.synthetic_control": (
            "PlaceboInference SimplexWeights SyntheticControlResult project_to_simplex "
            "synthetic_control synthetic_control_placebo synthetic_control_weights"
        ),
    },
    "uncertis.stats.conformal": {
        "uncertis.stats.conformal.adaptive": (
            "AdaptiveConformalPredictor AdaptiveConformalResult "
            "adaptive_conformal_intervals"
        ),
        "uncertis.stats.conformal.coverage": "CoverageReport empirical_coverage",
        "uncertis.stats.conformal.cross": "CVPlusRegressor cv_plus_regression",
        "uncertis.stats.conformal.grouped": (
            "MondrianConformalRegressor MondrianGroup mondrian_conformal_regression"
        ),
        "uncertis.stats.conformal.online": (
            "OnlineQuantileResult OnlineQuantileTracker online_quantile_intervals"
        ),
        "uncertis.stats.conformal.pvalues": (
            "ConformalOutlierResult conformal_outlier_detection conformal_p_values"
        ),
        "uncertis.stats.conformal.quantile": (
            "conformal_quantile conformal_rank lower_conformal_rank "
            "split_conformal_coverage"
        ),
        "uncertis.stats.conformal.regression": (
            "ConformalizedQuantileRegressor JackknifePlusRegressor PredictionInterval "
            "SplitConformalRegressor as_predictor conformalized_quantile_regression "
            "jackknife_plus_regression split_conformal_regression"
        ),
        "uncertis.stats.conformal.risk_control": (
            "ConformalRiskControlResult conformal_risk_control"
        ),
        "uncertis.stats.conformal.surrogate": (
            "SurrogateConformalResult VarianceSurrogate conformalize_surrogate"
        ),
        "uncertis.stats.conformal.weighted": (
            "WeightedConformalRegressor nonexchangeable_conformal_quantile "
            "nonexchangeable_coverage_gap nonexchangeable_split_conformal_regression "
            "weighted_conformal_quantile weighted_split_conformal_regression"
        ),
    },
    "uncertis.stats.descriptive": {
        "uncertis.stats.descriptive.accumulator_state": "AccumulatorStateError",
        "uncertis.stats.descriptive.bandwidth_selection": (
            "BandwidthSelection kde_bcv kde_loo_log_likelihood kde_ucv "
            "oversmoothed_bandwidth select_kde_bandwidth"
        ),
        "uncertis.stats.descriptive.binned_counts": "BinnedCounts",
        "uncertis.stats.descriptive.datasets": (
            "BORTKIEWICZ_HORSE_KICKS DATASETS DataColumn DataSet "
            "LIEBLEIN_ZELEN_BALL_BEARINGS NEWCOMB_PASSAGE_TIMES "
            "RUTHERFORD_GEIGER_SCINTILLATIONS STUDENT_SLEEP dataset_by_key"
        ),
        "uncertis.stats.descriptive.density": (
            "KernelDensity gaussian_kde kde_bandwidth"
        ),
        "uncertis.stats.descriptive.dependence": (
            "ChatterjeeResult DistanceCorrelationResult chatterjee_correlation "
            "distance_correlation distance_correlation_bivariate_normal"
        ),
        "uncertis.stats.descriptive.descriptive": (
            "covariance empirical_cdf mean pearson_correlation standard_deviation "
            "variance z_scores"
        ),
        "uncertis.stats.descriptive.exact_moments": "ExactMoments",
        "uncertis.stats.descriptive.log_weights": "LogWeightAccumulator",
        "uncertis.stats.descriptive.modality": "ModeCount count_modes",
        "uncertis.stats.descriptive.model_calls": "ModelCallCounter",
        "uncertis.stats.descriptive.multivariate_density": (
            "MultivariateKernelDensity gaussian_kde_multivariate "
            "multivariate_kde_factor multivariate_kde_loo_log_likelihood"
        ),
        "uncertis.stats.descriptive.order": (
            "excess_kurtosis interquartile_range median median_absolute_deviation "
            "quantile quantiles ranks skewness spearman_correlation trimmed_mean"
        ),
        "uncertis.stats.descriptive.robust_mean": (
            "CatoniMeanResult MedianOfMeansResult catoni_influence catoni_mean "
            "catoni_scale median_of_means median_of_means_block_count"
        ),
        "uncertis.stats.descriptive.shrinkage": (
            "LedoitWolfResult ledoit_wolf_covariance"
        ),
        "uncertis.stats.descriptive.streaming": (
            "ExceedanceCounter NonFiniteCounts P2Quantile ReservoirSampler "
            "RunningCovariance RunningMoments StreamingRunResult "
            "WeightedRunningMoments run_until"
        ),
    },
    "uncertis.stats.directional": {
        "uncertis.stats.directional.group_normal": "FusedNormal GroupNormal fuse",
        "uncertis.stats.directional.rotations": "DiffusedRotation MatrixFisher",
        "uncertis.stats.directional.sphere": "Bingham VonMisesFisher",
    },
    "uncertis.stats.distributions": {
        "uncertis.stats.distributions._base": (
            "ContinuousDistribution DiscreteDistribution"
        ),
        "uncertis.stats.distributions.bounded.beta": "Beta",
        "uncertis.stats.distributions.bounded.pert": "PERT",
        "uncertis.stats.distributions.bounded.triangular": "Triangular",
        "uncertis.stats.distributions.bounded.truncated_normal": "TruncatedNormal",
        "uncertis.stats.distributions.bounded.uniform": "Uniform",
        "uncertis.stats.distributions.derived.affine": "Affine",
        "uncertis.stats.distributions.derived.empirical": "Empirical",
        "uncertis.stats.distributions.derived.maximum_entropy": (
            "MaximumEntropy MaximumEntropyDiagnostics maximum_entropy"
        ),
        "uncertis.stats.distributions.derived.mixture": "Mixture",
        "uncertis.stats.distributions.derived.truncated": "Truncated",
        "uncertis.stats.distributions.discrete.bernoulli": "Bernoulli",
        "uncertis.stats.distributions.discrete.binomial": "Binomial",
        "uncertis.stats.distributions.discrete.categorical": "Categorical",
        "uncertis.stats.distributions.discrete.discrete_uniform": "DiscreteUniform",
        "uncertis.stats.distributions.discrete.geometric": "Geometric",
        "uncertis.stats.distributions.discrete.hypergeometric": "Hypergeometric",
        "uncertis.stats.distributions.discrete.negative_binomial": "NegativeBinomial",
        "uncertis.stats.distributions.discrete.poisson": "Poisson",
        "uncertis.stats.distributions.extreme.gev": "GeneralizedExtremeValue",
        "uncertis.stats.distributions.extreme.gpd": "GeneralizedPareto",
        "uncertis.stats.distributions.extreme.gumbel": "Gumbel",
        "uncertis.stats.distributions.location_scale._checked_tail": (
            "CheckedTail normal_upper_tail_checked"
        ),
        "uncertis.stats.distributions.location_scale.cauchy": "Cauchy",
        "uncertis.stats.distributions.location_scale.laplace": "Laplace",
        "uncertis.stats.distributions.location_scale.logistic": "Logistic",
        "uncertis.stats.distributions.location_scale.normal": "Normal",
        "uncertis.stats.distributions.location_scale.student_t": "StudentT",
        "uncertis.stats.distributions.positive.chi_square": "ChiSquare",
        "uncertis.stats.distributions.positive.exponential": "Exponential",
        "uncertis.stats.distributions.positive.fisher_f": "FisherF",
        "uncertis.stats.distributions.positive.gamma": "Gamma",
        "uncertis.stats.distributions.positive.lognormal": "LogNormal",
        "uncertis.stats.distributions.positive.pareto": "Pareto",
        "uncertis.stats.distributions.positive.rayleigh": "Rayleigh",
        "uncertis.stats.distributions.positive.weibull": "Weibull",
        "uncertis.stats.distributions.support": (
            "FiniteSupport IntegerSupport RealSupport"
        ),
    },
    "uncertis.stats.generative": {
        "uncertis.stats.generative.diagnostics": (
            "NormalizingConstant SampleMean importance_normalizing_constant "
            "kl_divergence_estimate mean_log_likelihood "
            "quadrature_normalizing_constant"
        ),
        "uncertis.stats.generative.energy": (
            "EnergyFit EnergyModel denoising_score_matching_objective "
            "fit_denoising_score_matching fit_score_matching score_matching_objective"
        ),
        "uncertis.stats.generative.flow_matching": (
            "FlowMatchingFit GaussianMarginalVelocity VelocityNetwork "
            "conditional_flow_path fit_flow_matching flow_log_density "
            "flow_matching_loss_and_gradient integrate_flow"
        ),
        "uncertis.stats.generative.flows": (
            "ActNorm AffineCoupling FlowFit FlowLayer NormalizingFlow Permutation "
            "PlanarFlow RadialFlow fit_flow real_nvp_flow"
        ),
        "uncertis.stats.generative.langevin": "LangevinResult sample_langevin",
        "uncertis.stats.generative.posterior_estimation": (
            "FlowMatchingPosterior fit_flow_matching_posterior"
        ),
        "uncertis.stats.generative.ratio_estimation": (
            "GridPosterior RatioEstimator fit_ratio_estimator ratio_loss_and_gradient"
        ),
    },
    "uncertis.stats.inference": {
        "uncertis.stats.inference.approximate.abc": (
            "ABCResult abc_rejection abc_smc euclidean_distance"
        ),
        "uncertis.stats.inference.approximate.amortized": (
            "AmortizedGaussianPosterior fit_amortized_gaussian_posterior"
        ),
        "uncertis.stats.inference.approximate.gaussian_vi": "VariationalResult advi",
        "uncertis.stats.inference.approximate.svgd": (
            "SVGDResult median_bandwidth stein_variational_gradient_descent "
            "svgd_direction"
        ),
        "uncertis.stats.inference.bayesian.conjugate": (
            "GaussianLinearPosterior NormalInverseGamma PosteriorPredictive "
            "PosteriorPredictiveCheck StudentTPredictive condition_linear_gaussian "
            "condition_linear_normal_inverse_gamma gaussian_log_likelihood "
            "posterior_predictive posterior_predictive_check student_t_cdf "
            "student_t_quantile"
        ),
        "uncertis.stats.inference.bayesian.elicitation": (
            "CalibrationScore CookeResult CutoffCandidate DecisionMakerScore "
            "ElicitedFitComparison ExpertAssessment InformationScore LogarithmicPool "
            "QuantileFit ThreePointFit VincentizedLaw compare_elicited_fits "
            "cooke_bin_probabilities cooke_calibration cooke_classical_model "
            "cooke_decision_maker_law cooke_information cooke_intrinsic_ranges "
            "cooke_weights fit_from_quantiles linear_opinion_pool "
            "logarithmic_opinion_pool pert_from_quantiles pert_from_three_points "
            "quantile_average triangular_from_quantiles triangular_from_three_points"
        ),
        "uncertis.stats.inference.bayesian.psis": (
            "GeneralizedParetoFit ImportanceEstimate PSISLOOResult PSISResult "
            "fit_generalized_pareto pareto_k_threshold pareto_smooth psis_expectation "
            "psis_loo psis_tail_size"
        ),
        "uncertis.stats.inference.bayesian.sbc": (
            "SBCResult rank_statistic simulation_based_calibration"
        ),
        "uncertis.stats.inference.estimation.continuous_mle": (
            "fit_gamma_mle fit_lognormal_mle fit_multivariate_normal_mle "
            "fit_normal_mle fit_weibull_mle"
        ),
        "uncertis.stats.inference.estimation.count_distributions": (
            "CountFit CountGoodnessOfFit count_goodness_of_fit "
            "fit_negative_binomial_counts fit_poisson_counts poisson_mean_interval"
        ),
        "uncertis.stats.inference.estimation.estimator_properties": (
            "ConsistencyRow EstimatorEvaluation EstimatorRisk MLEEfficiency "
            "RaoBlackwellComparison SufficiencyCheck check_sufficiency "
            "consistency_profile cramer_rao_bound evaluate_estimator "
            "minimum_mse_variance_divisor mle_efficiency "
            "normal_variance_estimator_risk poisson_zero_indicator "
            "poisson_zero_probability_risks poisson_zero_rao_blackwell "
            "uniform_maximum_risks"
        ),
        "uncertis.stats.inference.estimation.fitting": (
            "BETA_FAMILY BootstrapGoodnessOfFit CandidateAssessment DistributionFamily "
            "EXPONENTIAL_FAMILY FitResult FittableDistribution GAMMA_FAMILY GEV_FAMILY "
            "GUMBEL_FAMILY LOGISTIC_FAMILY LOGNORMAL_FAMILY ModelSelectionResult "
            "ModelSelectionWarning NORMAL_FAMILY STANDARD_FAMILIES STUDENT_T_FAMILY "
            "UNIFORM_FAMILY WEIBULL_FAMILY akaike_weights bootstrap_goodness_of_fit "
            "family_by_name fit_distribution information_criteria pp_points qq_points "
            "select_distribution"
        ),
        "uncertis.stats.inference.estimation.moments": (
            "MOMENT_FAMILIES MomentFitResult fit_distribution_moments"
        ),
        "uncertis.stats.inference.estimation.parameter_bands": (
            "ParameterUncertaintyBand parameter_uncertainty_band"
        ),
        "uncertis.stats.inference.mcmc.core": (
            "ConvergenceWarning LaplaceApproximation LogDensity MCMCResult MarkovChain "
            "ParameterSummary adaptive_metropolis bulk_effective_sample_size "
            "convergence_warnings effective_sample_size laplace_approximation "
            "mcse_quantile monte_carlo_standard_error quantile_effective_sample_size "
            "random_walk_metropolis rank_normalized_rhat split_rhat summarize_draws "
            "tail_effective_sample_size"
        ),
        "uncertis.stats.inference.mcmc.delayed_acceptance": (
            "DelayedAcceptanceResult delayed_acceptance_metropolis"
        ),
        "uncertis.stats.inference.mcmc.ensemble": (
            "EnsembleResult LocalKernel ParallelTemperingResult parallel_tempering "
            "stretch_move_sampler"
        ),
        "uncertis.stats.inference.mcmc.hamiltonian": (
            "GradientFunction HamiltonianChainStatistics HamiltonianResult "
            "adaptation_windows hamiltonian_energy hamiltonian_monte_carlo "
            "hamiltonian_warnings leapfrog no_u_turn_sampler"
        ),
        "uncertis.stats.inference.mcmc.hierarchical": (
            "BetaBinomialEmpiricalBayes HierarchicalNormalPosterior "
            "HierarchicalNormalSamples beta_binomial_log_likelihood fit_beta_binomial "
            "half_cauchy_log_prior hierarchical_normal_posterior "
            "non_centered_log_density sample_hierarchical_normal shrinkage_factors"
        ),
        "uncertis.stats.inference.mcmc.langevin": (
            "mala_log_acceptance_ratio metropolis_adjusted_langevin"
        ),
        "uncertis.stats.inference.mcmc.nested_rhat": "NestedRhat nested_rhat",
        "uncertis.stats.inference.mcmc.pcn": "preconditioned_crank_nicolson",
        "uncertis.stats.inference.mcmc.predictive_checks": (
            "PosteriorPredictivePValues PredictiveStatisticCheck pit_uniformity "
            "pit_values posterior_predictive_pvalues"
        ),
        "uncertis.stats.inference.mcmc.slice": "elliptical_slice_sampler slice_sampler",
        "uncertis.stats.inference.mcmc.smc": "SMCResult sequential_monte_carlo",
        "uncertis.stats.inference.mcmc.transitional": (
            "EvidenceDecomposition HierarchicalCalibrationResult "
            "ModelAveragedPredictive ModelSelection TMCMCResult decompose_log_evidence "
            "hierarchical_calibration model_averaged_predictive model_class_selection "
            "transitional_mcmc"
        ),
        "uncertis.stats.inference.multivariate.clustering": (
            "KMeansResult kmeans silhouette_samples silhouette_score"
        ),
        "uncertis.stats.inference.multivariate.components": (
            "FactorAnalysisResult PrincipalComponents VarimaxResult factor_analysis "
            "principal_components varimax"
        ),
        "uncertis.stats.inference.multivariate.discriminant": (
            "LinearDiscriminant QuadraticDiscriminant fit_linear_discriminant "
            "fit_quadratic_discriminant"
        ),
        "uncertis.stats.inference.multivariate.em": (
            "CensoredNormalFit EMMonotonicityWarning EMResult "
            "censored_normal_log_likelihood expectation_maximization "
            "fit_censored_normal"
        ),
        "uncertis.stats.inference.multivariate.missing": (
            "IncompleteNormalFit LittleMCARResult MissingPattern MultipleImputation "
            "NormalInverseWishartPrior PooledEstimate complete_cases "
            "fit_incomplete_multivariate_normal impute_multivariate_normal "
            "incomplete_normal_log_likelihood little_mcar_test mean_impute "
            "missing_pattern pool_estimates sample_inverse_wishart"
        ),
        "uncertis.stats.inference.multivariate.mixtures": (
            "GaussianMixture GaussianMixtureFit MixtureSelection fit_gaussian_mixture "
            "kmeans_plus_plus select_gaussian_mixture"
        ),
        "uncertis.stats.inference.regression._ml_tools": "MarginalEffects",
        "uncertis.stats.inference.regression.categorical": (
            "BrantTest MultinomialLogitResult OrdinalRegressionResult brant_test "
            "fit_multinomial_logit fit_ordinal_logistic"
        ),
        "uncertis.stats.inference.regression.count": (
            "CountRegressionResult OverdispersionTest fit_negative_binomial_regression "
            "fit_poisson_regression poisson_overdispersion_test"
        ),
        "uncertis.stats.inference.regression.curve_bands": "CurveBand regression_band",
        "uncertis.stats.inference.regression.glm": (
            "GLMConvergenceWarning GLMFamily GLMResult SeparationError "
            "SeparationWarning fit_glm glm_family"
        ),
        "uncertis.stats.inference.regression.least_squares": (
            "LinearRegressionResult fit_simple_linear_regression"
        ),
        "uncertis.stats.inference.regression.linear_models": (
            "ColumnEncoding DesignMatrix LinearModelResult LinearPrediction "
            "RankDeficientDesignError design_matrix fit_linear_model "
            "variance_inflation_factors"
        ),
        "uncertis.stats.inference.regression.marginal_means": (
            "MarginalContrast MarginalMean MarginalMeans marginal_means"
        ),
        "uncertis.stats.inference.regression.mixed_models": (
            "ContrastTest GeneralizedLinearMixedModelResult KenwardRogerTest "
            "LinearMixedModelResult MixedModelConvergenceWarning "
            "MixedModelLikelihoodRatioTest RandomEffectEstimates RandomEffectTerm "
            "VarianceComponent fit_generalized_linear_mixed_model "
            "fit_linear_mixed_model glmm_deviance kenward_roger_covariance "
            "kenward_roger_test mixed_model_likelihood_ratio_test random_effect"
        ),
        "uncertis.stats.inference.regression.model_comparison": (
            "AnovaRow AnovaTable BreuschPaganTest NestedFTest breusch_pagan_test "
            "durbin_watson factorial_design linear_model_anova nested_f_test"
        ),
        "uncertis.stats.inference.regression.model_limits": "ModelLimit model_limits",
        "uncertis.stats.inference.regression.nonlinearity": "Nonlinearity nonlinearity",
        "uncertis.stats.inference.regression.quantile": (
            "QuantileRegressionResult check_loss fit_quantile_regression"
        ),
        "uncertis.stats.inference.regression.regularization": (
            "CrossValidationResult ElasticNetResult RidgeResult "
            "cross_validate_elastic_net elastic_net_path fit_elastic_net fit_ridge "
            "kfold_assignment"
        ),
        "uncertis.stats.inference.regression.robust": (
            "BISQUARE_TUNING HUBER_TUNING RobustLocationResult RobustRegressionResult "
            "TheilSenResult fit_robust_linear_model psi_function robust_location "
            "theil_sen_slope"
        ),
        "uncertis.stats.inference.regression.zero_count": (
            "VuongTest ZeroCountResult fit_hurdle fit_zero_inflated vuong_test"
        ),
        "uncertis.stats.inference.smoothing.additive_models": (
            "AdditiveModelFit AdditiveTerm PartialDependence backfit_additive_model "
            "fit_additive_model partial_dependence"
        ),
        "uncertis.stats.inference.smoothing.smoothing": (
            "IsotonicBlock IsotonicFit KernelRegressionFit LoessFit "
            "isotonic_regression kernel_regression loess"
        ),
        "uncertis.stats.inference.smoothing.splines": (
            "PSplineFit SmoothBand SmoothingSplineFit bspline_basis "
            "bspline_design_matrix difference_penalty fit_pspline fit_smoothing_spline "
            "uniform_knots"
        ),
        "uncertis.stats.inference.testing.anderson_darling": (
            "anderson_darling_asymptotic_cdf anderson_darling_cdf"
        ),
        "uncertis.stats.inference.testing.anytime_valid": (
            "BettingTestResult ConfidenceSequence EBenjaminiHochbergResult "
            "SplitLikelihoodRatioResult betting_confidence_sequence betting_mean_test "
            "calibrate_p_value e_benjamini_hochberg e_to_p_value merge_e_values "
            "paired_betting_test split_likelihood_ratio_test"
        ),
        "uncertis.stats.inference.testing.confidence": (
            "ConfidenceInterval clopper_pearson_bound clopper_pearson_interval "
            "normal_mean_confidence_interval student_t_mean_confidence_interval "
            "wilson_score_interval zero_failure_sample_size"
        ),
        "uncertis.stats.inference.testing.contingency": (
            "ContingencyResiduals McNemarResult TwoByTwoMeasures contingency_residuals "
            "mcnemar_test two_by_two_measures"
        ),
        "uncertis.stats.inference.testing.cramer_von_mises": (
            "cramer_von_mises_asymptotic_cdf cramer_von_mises_asymptotic_sf "
            "cramer_von_mises_cdf cramer_von_mises_sf"
        ),
        "uncertis.stats.inference.testing.edf": (
            "AndersonDarlingResult CramerVonMisesResult KolmogorovSmirnovResult "
            "TwoSampleKolmogorovSmirnovResult anderson_darling_test "
            "cramer_von_mises_test kolmogorov_smirnov_test "
            "kolmogorov_smirnov_two_sample_test"
        ),
        "uncertis.stats.inference.testing.fisher_exact": (
            "FisherExactRxCResult fisher_exact_rxc_test"
        ),
        "uncertis.stats.inference.testing.ksample": (
            "ClassicalTestResult PairwiseComparison PairwiseComparisonResult "
            "bartlett_test brown_forsythe_test cochran_q_test dunn_test "
            "fligner_killeen_test friedman_test kruskal_wallis_test levene_test "
            "shapiro_wilk_coefficients shapiro_wilk_test sign_test tukey_hsd_test "
            "welch_anova"
        ),
        "uncertis.stats.inference.testing.multiple_testing": (
            "MultipleTestingResult adjust_p_values"
        ),
        "uncertis.stats.inference.testing.normality": (
            "EDFNormalityTest NormalityTests cramer_von_mises_statistic "
            "lilliefors_p_value normality_tests"
        ),
        "uncertis.stats.inference.testing.parametric": (
            "AnovaResult BinomialTestResult ChiSquareTestResult EquivalenceTestResult "
            "FisherExactResult InputRoundingWarning SmallExpectedCountWarning "
            "TTestResult binomial_test chi_square_goodness_of_fit "
            "chi_square_independence_test fisher_exact_test one_sample_t_test "
            "one_way_anova paired_t_test tost_equivalence_test two_sample_t_test "
            "welch_satterthwaite_df"
        ),
        "uncertis.stats.inference.testing.power": (
            "SampleSizeResult cohens_d hedges_correction hedges_g "
            "pooled_standard_deviation required_sample_size t_test_power z_test_power"
        ),
        "uncertis.stats.inference.testing.prediction_powered": (
            "PredictionPoweredMean prediction_powered_mean prediction_powered_variance "
            "prediction_powered_weight"
        ),
        "uncertis.stats.inference.testing.rank_tests": (
            "RankTestResult mann_whitney_u_distribution mann_whitney_u_test "
            "signed_rank_distribution wilcoxon_signed_rank_test"
        ),
        "uncertis.stats.inference.testing.resampling": (
            "BootstrapInterval BootstrapResult JackknifeResult PermutationTestResult "
            "bootstrap bootstrap_confidence_interval jackknife permutation_test"
        ),
        "uncertis.stats.inference.testing.sampling_distributions": (
            "chi_square_sf f_sf noncentral_t_cdf standard_normal_cdf "
            "standard_normal_sf student_t_sf student_t_two_sided_p"
        ),
        "uncertis.stats.inference.testing.studentized_range": (
            "studentized_range_cdf studentized_range_quantile studentized_range_sf"
        ),
    },
    "uncertis.stats.inference.ppl": {
        "uncertis.stats.inference.ppl._api": (
            "PosteriorSamples PredictiveSamples fit_advi laplace posterior_predictive "
            "predictive_pvalues prior_predictive sample tune_pseudo_priors"
        ),
        "uncertis.stats.inference.ppl._discrete": "DiscreteDraws TruncatedDiscrete",
        "uncertis.stats.inference.ppl._errors": "ModelSpecificationError",
        "uncertis.stats.inference.ppl._program": (
            "Bijection LogDensityTerms ModelHandle ModelIR PseudoPrior SiteInfo "
            "TracedStructure bijection_for condition elementwise trace"
        ),
        "uncertis.stats.inference.ppl._structured": "OrderedVector StructuredSupport",
    },
    "uncertis.stats.inference.survival": {
        "uncertis.stats.inference.survival.competing_risks": (
            "CumulativeIncidenceEstimate cumulative_incidence "
            "cumulative_incidence_curves"
        ),
        "uncertis.stats.inference.survival.cox": (
            "CoxModelResult PartialLikelihood cox_partial_likelihood fit_cox_model"
        ),
        "uncertis.stats.inference.survival.data": (
            "RiskSetRow SurvivalData survival_data"
        ),
        "uncertis.stats.inference.survival.nonparametric": (
            "KaplanMeierEstimate LogRankResult NelsonAalenEstimate "
            "RestrictedMeanSurvival SurvivalQuantile kaplan_meier log_rank_test "
            "nelson_aalen"
        ),
        "uncertis.stats.inference.survival.parametric": (
            "ParametricSurvivalFit fit_parametric_survival"
        ),
        "uncertis.stats.inference.survival.restricted_mean": (
            "RestrictedMeanComparison compare_restricted_means restricted_mean_survival"
        ),
    },
    "uncertis.stats.information": {
        "uncertis.stats.information._units": "InformationUnit UNITS",
        "uncertis.stats.information.channels": (
            "ChannelCapacity CodeSize PowerAllocation Quantizer best_quantizer "
            "channel_capacity code_error_bound vector_channel_capacity water_filling"
        ),
        "uncertis.stats.information.conditional": (
            "CountEntropy IndependenceTest conditional_independence_test "
            "conditional_information count_entropy transfer_entropy"
        ),
        "uncertis.stats.information.context_trees": "ContextTrees fit_context_trees",
        "uncertis.stats.information.dependence": (
            "InformationParts JointInformation finite_information information_parts "
            "normal_information"
        ),
        "uncertis.stats.information.description_length": (
            "ShortestHistogram description_length multinomial_regret "
            "parametric_complexity shortest_histogram"
        ),
        "uncertis.stats.information.differential": (
            "beta_entropy differential_entropy exponential_entropy gamma_entropy "
            "gev_entropy kl_multivariate_normal kl_normal lognormal_entropy "
            "multivariate_normal_entropy normal_entropy uniform_entropy"
        ),
        "uncertis.stats.information.discrete": (
            "conditional_entropy cross_entropy entropy jensen_shannon_divergence "
            "joint_entropy kl_divergence marginals mutual_information"
        ),
        "uncertis.stats.information.divergences": (
            "alpha_divergence alpha_divergence_gaussian bhattacharyya_coefficient "
            "bhattacharyya_distance bhattacharyya_distance_gaussian hellinger_distance "
            "hellinger_distance_gaussian renyi_divergence renyi_divergence_gaussian "
            "total_variation_distance total_variation_gaussian_shared_covariance "
            "total_variation_normal"
        ),
        "uncertis.stats.information.estimators": (
            "kozachenko_leonenko_entropy ksg_mutual_information"
        ),
        "uncertis.stats.information.families": "ExponentialFamily NearestLaw",
        "uncertis.stats.information.geometry": (
            "bernoulli_fisher_information beta_fisher_information "
            "binomial_fisher_information categorical_fisher_information "
            "exponential_fisher_information fisher_information fisher_rao_bernoulli "
            "fisher_rao_binomial fisher_rao_categorical fisher_rao_exponential "
            "fisher_rao_normal fisher_rao_normal_mean fisher_rao_poisson "
            "gamma_fisher_information multivariate_normal_mean_fisher_information "
            "normal_fisher_information numerical_fisher_information "
            "poisson_fisher_information"
        ),
        "uncertis.stats.information.limits": (
            "ErrorLimits EstimateBound chernoff_information fano_bound "
            "interval_risk_bound observations_needed test_error_limits two_point_bound"
        ),
        "uncertis.stats.information.normal_laws": "NormalGeodesic normal_geodesic",
        "uncertis.stats.information.projection": (
            "FittedTable Projection fit_margins information_projection"
        ),
        "uncertis.stats.information.rate_distortion": (
            "Bottleneck RateDistortion ReverseWaterFilling information_bottleneck "
            "rate_distortion reverse_water_filling squared_error_rate"
        ),
        "uncertis.stats.information.sliced": (
            "SlicedWassersteinResult empirical_wasserstein_1d sliced_wasserstein"
        ),
        "uncertis.stats.information.transport": (
            "OptimalityCertificate SinkhornResult TransportPlan discrete_wasserstein "
            "exact_transport power_cost_matrix sinkhorn sinkhorn_divergence "
            "squared_euclidean_cost_matrix transport_certificate"
        ),
        "uncertis.stats.information.unbalanced": (
            "UnbalancedSinkhornResult unbalanced_sinkhorn"
        ),
        "uncertis.stats.information.wasserstein": (
            "GaussianBarycenter QuantileBarycenter bures_distance gaussian_barycenter "
            "gaussian_wasserstein normal_wasserstein quantile_barycenter "
            "quantile_wasserstein"
        ),
    },
    "uncertis.stats.multivariate": {
        "uncertis.numerics.linalg.dense": "Matrix Vector",
        "uncertis.stats.multivariate.ball_probability": (
            "BallProbability MaximumBallProbability gaussian_ball_probability "
            "gaussian_disc_probability isotropic_gaussian_ball_probability "
            "maximum_disc_probability noncentral_chi_square_cdf small_disc_probability"
        ),
        "uncertis.stats.multivariate.batch_normal": "BatchLogDensity batch_log_pdf",
        "uncertis.stats.multivariate.conjugate": (
            "DirichletPosterior NormalInverseWishart NormalInverseWishartPosterior "
            "dirichlet_posterior normal_inverse_wishart_posterior"
        ),
        "uncertis.stats.multivariate.dirichlet": "Dirichlet",
        "uncertis.stats.multivariate.lkj": (
            "LKJCholesky LKJCorrelation lkj_log_normalizer"
        ),
        "uncertis.stats.multivariate.multinomial": "DirichletMultinomial Multinomial",
        "uncertis.stats.multivariate.normal": "MultivariateNormal",
        "uncertis.stats.multivariate.quadratic_form": "NormalQuadraticForm",
        "uncertis.stats.multivariate.student_t": "MultivariateStudentT",
        "uncertis.stats.multivariate.tracy_widom": (
            "LargestEigenvalueTest TracyWidom largest_eigenvalue_test"
        ),
        "uncertis.stats.multivariate.transforms": (
            "DeltaMethodResult TransformedDensity delta_method transformed_density"
        ),
        "uncertis.stats.multivariate.wishart": (
            "InverseWishart Wishart multivariate_log_gamma"
        ),
    },
    "uncertis.stats.probability": {
        "uncertis.stats.probability.counting": (
            "combinations factorial multiplication_rule permutations"
        ),
        "uncertis.stats.probability.finite": (
            "FiniteEvent FiniteProbabilityMeasure FiniteSampleSpace"
        ),
        "uncertis.stats.probability.limit_theorems": (
            "BERRY_ESSEEN_CONSTANT CLTErrorRow DeltaMethodComparison SummandLaw "
            "TailBoundComparison bernoulli_summand bernstein_bound berry_esseen_bound "
            "chebyshev_bound clt_error_profile compare_tail_bounds "
            "delta_method_bernoulli delta_method_exponential_reciprocal "
            "delta_method_normal_exp delta_method_normal_square delta_method_variance "
            "edgeworth_cdf exponential_summand hoeffding_bound "
            "kolmogorov_distance_to_normal normal_summand sample_mean_two_sided_tail "
            "sample_mean_upper_tail standardized_mean_cdf"
        ),
        "uncertis.stats.probability.measure": (
            "CompletenessCheck FiniteMeasurableSpace FiniteMeasure FubiniCheck "
            "check_completeness is_complete_statistic is_sigma_algebra"
        ),
        "uncertis.stats.probability.random_variables": (
            "FiniteJointDistribution FiniteRandomVariable"
        ),
    },
    "uncertis.stats.processes": {
        "uncertis.stats.processes.continuous": (
            "BrownianMotion CompoundPoissonProcess GeometricBrownianMotion JumpLaw "
            "OrnsteinUhlenbeck PoissonProcess SamplePath brownian_increments "
            "uniform_grid"
        ),
        "uncertis.stats.processes.ctmc": (
            "BoundedValue CTMCAbsorption CTMCPath ContinuousTimeMarkovChain "
            "OccupancySolution TransientSolution"
        ),
        "uncertis.stats.processes.first_passage": "FirstPassage first_passage",
        "uncertis.stats.processes.hidden_markov": (
            "HiddenMarkovFit HiddenMarkovModel NormalReadings PoissonReadings "
            "StateProbabilities TableReadings fit_hidden_markov"
        ),
        "uncertis.stats.processes.markov": "AbsorptionAnalysis MarkovChain",
        "uncertis.stats.processes.neural_sde": (
            "DIFFUSION_MODELS NeuralSDE NeuralSDEFit VectorSamplePath fit_neural_sde"
        ),
        "uncertis.stats.processes.quadratic_functionals": "SquaredPathLaw",
        "uncertis.stats.processes.random_fields": (
            "CovarianceKernel ExponentialKLMode KERNEL_FAMILIES KarhunenLoeveExpansion "
            "QUADRATURE_RULES as_points covariance_matrix exponential_kernel_kl_modes "
            "gauss_legendre interval_rule karhunen_loeve karhunen_loeve_interval "
            "rectangle_rule"
        ),
        "uncertis.stats.processes.score_diffusion": (
            "DiffusionSample ForwardSDE GaussianScore ODE_METHODS ScoreNetwork "
            "TrainedScore VarianceExplodingSDE VariancePreservingSDE perturb "
            "perturbation_moments predictor_corrector_sample probability_flow_map "
            "probability_flow_sample reverse_sde_sample train_score_network"
        ),
        "uncertis.stats.processes.sde": (
            "ConvergenceStudy SCHEMES ScalarSDE empirical_order euler_maruyama "
            "milstein solve_sde strong_convergence_study weak_convergence_study"
        ),
        "uncertis.stats.processes.semi_markov": (
            "RenewalCurve SemiMarkovAbsorption SemiMarkovEstimate SemiMarkovMonteCarlo "
            "SemiMarkovProcess SemiMarkovTransient SemiMarkovTransitionMatrix"
        ),
        "uncertis.stats.processes.surface_fields": "SurfaceField SurfacePrediction",
        "uncertis.stats.processes.triggered_events": (
            "TriggeredEvents TriggeredEventsFit fit_triggered_events"
        ),
    },
    "uncertis.stats.timeseries": {
        "uncertis.stats.timeseries.arma": (
            "ARIMAFit ARIMAForecast ARMAStateSpace ResidualDiagnostics "
            "YuleWalkerResult arma_autocovariance arma_log_likelihood arma_state_space "
            "fit_arima forecast_arima simulate_arima simulate_arma yule_walker"
        ),
        "uncertis.stats.timeseries.changepoint": (
            "CUSUMResult ChangePointResult Segment cusum_test kolmogorov_sf pelt "
            "robust_noise_variance"
        ),
        "uncertis.stats.timeseries.descriptive": (
            "ClassicalDecomposition DurbinLevinsonResult LjungBoxResult acf "
            "autocovariance bartlett_band centered_moving_average "
            "classical_decomposition difference durbin_levinson ljung_box pacf "
            "seasonal_difference undifference white_noise_band"
        ),
        "uncertis.stats.timeseries.garch": (
            "ARCHTestResult GARCHDiagnostics GARCHFit GARCHForecast GARCHSimulation "
            "arch_lm_test fit_garch garch_log_likelihood garch_variances "
            "simulate_garch"
        ),
        "uncertis.stats.timeseries.online_changepoint": (
            "GammaPoissonPrior NormalInverseGammaPrior OnlineChangePointResult "
            "bayesian_online_changepoint"
        ),
        "uncertis.stats.timeseries.polynomials": (
            "RootCheck ar_root_check coefficients_to_pacf is_invertible is_stationary "
            "ma_root_check pacf_to_coefficients polynomial_roots psi_weights"
        ),
        "uncertis.stats.timeseries.reconciliation": (
            "HierarchyStructure ReconciliationResult ShrunkCovariance "
            "hierarchy_summing_matrix reconcile_forecasts shrink_covariance"
        ),
        "uncertis.stats.timeseries.smoothing": (
            "ExponentialSmoothingFit holt_linear simple_exponential_smoothing"
        ),
        "uncertis.stats.timeseries.unit_root": (
            "ADFResult KPSSResult adf_critical_values adf_simulated_p_value adf_test "
            "kpss_asymptotic_sf kpss_critical_values kpss_test newey_west_variance"
        ),
        "uncertis.stats.timeseries.var": (
            "GrangerCausalityResult ImpulseResponseBands VARFit VARForecast "
            "VAROrderSelection fit_var select_var_order simulate_var"
        ),
    },
    "uncertis.uq": {
        "uncertis.uq.bayesian.correlated": (
            "CorrelatedOutput GaussianJointPosterior gauss_hermite_rule "
            "gaussian_joint_posterior joint_posterior_from_samples "
            "propagate_correlated_quadrature propagate_correlated_sampling "
            "propagate_joint_samples straight_line_posterior"
        ),
        "uncertis.uq.bayesian.nonlinear": (
            "CoverageStudy OutputPosterior PiecewiseLinearCdf SampledOutput "
            "coverage_study propagate_quadrature propagate_sampling shortest_interval"
        ),
        "uncertis.uq.bayesian.nonnormal": (
            "ErrorLaw LocationPosterior LocationPrior RectangularPosterior "
            "flat_location_prior laplace_errors location_posterior "
            "normal_location_prior rectangular_posterior student_t_errors"
        ),
        "uncertis.uq.bayesian.output": (
            "DrawSummary IndependentTCombination JointNormalInverseGamma "
            "common_variance_inputs linear_output_independent linear_output_posterior "
            "sample_common_variance_output sample_independent_output summarize_draws"
        ),
        "uncertis.uq.bayesian.reading_laws": (
            "ReadingLaw ReadingPosterior StudentTLocationPrior arcsine_posterior "
            "arcsine_reading_law laplace_reading_law reading_law reading_posterior "
            "rectangular_reading_law student_t_location_prior student_t_reading_law "
            "triangular_posterior triangular_reading_law"
        ),
        "uncertis.uq.bayesian.scale_priors": (
            "ScaleMixturePosterior ScalePrior gauss_legendre_rule half_cauchy_prior "
            "half_normal_prior log_uniform_prior power_prior_posterior "
            "scale_prior_posterior uniform_prior"
        ),
        "uncertis.uq.bayesian.type_a": (
            "BayesianTypeA MeanPosterior NormalInverseGamma TypeAComparisonRow "
            "bayesian_standard_uncertainty bayesian_type_a credible_interval "
            "mean_posterior normal_inverse_gamma_prior normal_inverse_gamma_update "
            "reference_prior type_a_comparison_table"
        ),
        "uncertis.uq.gum.budget": (
            "AdaptiveMonteCarloResult BudgetEntry CombinedUncertainty Contribution "
            "ExpandedUncertainty GumValidation LinearizationCheck ModelBudget "
            "MonteCarloResult QuantityKind UncertaintyBudget "
            "adaptive_monte_carlo_budget adaptive_monte_carlo_budget_procedure "
            "adaptive_stopping_rule average_standard_deviation budget_from_model "
            "compare_with_law_of_propagation monte_carlo_budget numerical_tolerance "
            "sample_coverage_intervals"
        ),
        "uncertis.uq.gum.curve_functionals": (
            "CurveFunctionalCoverage IntegratedQuantity PeakEstimate PeakMonteCarlo "
            "functional_cross_covariance functional_sample_covariance "
            "integral_coverage_study integral_of_curve peak_coverage_study "
            "peak_functional_covariance peak_monte_carlo peak_of_curve simpson_weights "
            "trapezoid_weights"
        ),
        "uncertis.uq.gum.functional": (
            "CurveBand CurveBandCoverage FunctionalComparison FunctionalPropagation "
            "band_coverage compare_functional gaussian_band propagate_functional_gum "
            "propagate_functional_mc simultaneous_band"
        ),
        "uncertis.uq.gum.monte_carlo": (
            "ArcsineLaw CurvilinearTrapezoid DensityRegion GaussianSummaryCheck "
            "IntervalComparison JointCoverageFactors OutputSummary SampleSummary "
            "SignedRankInterval batch_standard_deviations bivariate_normal_box_factor "
            "bivariate_normal_box_probability bonferroni_box_factor compare_intervals "
            "draw_independent draw_multivariate_normal draw_multivariate_t "
            "gaussian_summary_check highest_density_region joint_coverage_factors "
            "moments_exist monte_carlo_vector propagate_samples rice_moments "
            "scaled_student_t signed_rank_interval smallest_degrees_of_freedom "
            "uniform_sum_cdf uniform_sum_quantile"
        ),
        "uncertis.uq.gum.propagation": (
            "GaussianQuadraticMoments GumPropagation ImplicitPropagation "
            "LinearizationRow LinearizationTable MatrixDefiniteness TypeAEvaluation "
            "VectorTypeAEvaluation WelchSatterthwaite chi_square_radius "
            "complex_product complex_quotient flag_repeated_inputs "
            "gaussian_quadratic_moments implicit_propagation joint_box_coverage "
            "joint_box_halfwidth linearization_table matrix_definiteness "
            "polar_to_rectangular propagate_gum type_a_evaluation "
            "type_a_vector_evaluation type_b_standard_uncertainty welch_satterthwaite "
            "welch_satterthwaite_correlated"
        ),
        "uncertis.uq.pbox.infinite": (
            "dependency_free_cdf_bounds dependency_free_pbox pbox_extremum "
            "pbox_monotone_infinite pbox_monotone_unary pbox_quotient_infinite "
            "quotient_dependency_free_bounds"
        ),
        "uncertis.uq.pbox.intervals": (
            "CdfBounds Interval IntervalEnclosure LinearCurveMoments MomentComparison "
            "PBox check_against_moments frechet_cdf_bounds interval_abs interval_cos "
            "interval_exp interval_log interval_sin interval_sqrt law_moments "
            "linear_curve_moments monotone_range monotonicity_violations "
            "natural_extension pbox_condense pbox_envelope pbox_from_interval "
            "pbox_from_law pbox_from_quantile_bounds pbox_negate pbox_product pbox_sum "
            "propagate_functional_laws rectangular_law refine_range student_t_law "
            "triangular_law"
        ),
        "uncertis.uq.pbox.operations": (
            "dependency_bounds minmax_cdf_bounds pbox_maximum pbox_minimum "
            "pbox_monotone pbox_quotient product_dependency_bounds "
            "quotient_dependency_bounds"
        ),
        "uncertis.uq.pbox.signed_quotient": (
            "SignedQuotientCoupling signed_quotient_cdf_bounds "
            "signed_quotient_extremal_coupling"
        ),
        "uncertis.uq.sources.covariance": (
            "SourceGraphCovariance source_graph_covariance"
        ),
        "uncertis.uq.sources.graph": (
            "EvaluationType MeasurementSource SourceGraph SourceLaw SourceObservation "
            "SourceScope"
        ),
        "uncertis.uq.sources.likelihood": "SourceLikelihood",
        "uncertis.uq.sources.linear_model": (
            "GoalInformation LinearSourceModel LinearSourcePosterior MapEstimate "
            "SourceAllocation SourceAllocationSearch SourceData "
            "search_source_allocation shared_offset_model"
        ),
        "uncertis.uq.sources.records": "SourceGraphRecord",
        "uncertis.uq.sources.transformations": (
            "Transformation TransformationRegistry default_transformations"
        ),
        "uncertis.uq.sparse_grid.beta_lognormal": (
            "BetaPosterior LognormalPosterior beta_gauss_rule "
            "beta_lognormal_sparse_grid_rule beta_recurrence beta_rule_moment_error "
            "propagate_beta_lognormal_sparse_grid"
        ),
        "uncertis.uq.sparse_grid.copula": (
            "copula_correlation_from_spearman copula_input_value "
            "copula_sparse_grid_rule copula_spearman_rho correlation_cholesky_factor "
            "propagate_copula_sparse_grid"
        ),
        "uncertis.uq.sparse_grid.correlated": (
            "GammaPosterior StudentTPosterior correlated_sparse_grid_rule "
            "gauss_laguerre_rule mixed_sparse_grid_rule "
            "propagate_correlated_sparse_grid propagate_mixed_sparse_grid"
        ),
        "uncertis.uq.sparse_grid.posteriors": (
            "NormalPosterior SparseGridOutput SparseGridRule UniformPosterior "
            "propagate_sparse_grid sparse_grid_rule"
        ),
        "uncertis.uq.verification.evaluation": (
            "EvaluationBudgetExceeded EvaluationCache FAILURE_POLICIES "
            "FailedEvaluation FailureLog FailurePolicy FrozenMapping "
            "ModelEvaluationError json_safe"
        ),
        "uncertis.uq.verification.experiment": (
            "ComputationalExperiment RefinementStudy refinement_study "
            "run_computational_experiment"
        ),
        "uncertis.uq.verification.record": (
            "ProblemDirection StageLike StepGuide StepStatus UQWorkflowRecord "
            "WORKFLOW_GUIDE WorkflowEntry WorkflowStep"
        ),
        "uncertis.uq.verification.solution": (
            "ConvergenceType DEFAULT_SAFETY_FACTOR GridConvergenceResult "
            "LeastSquaresConvergence NumericalErrorBudget NumericalErrorDistribution "
            "SolutionVerification UNRELIABLE_SAFETY_FACTOR classify_convergence "
            "grid_convergence_index least_squares_convergence "
            "observed_order_of_accuracy representative_spacing "
            "richardson_extrapolation verify_solution"
        ),
        "uncertis.uq.verification.vocabulary": (
            "ForwardModel QuantityOfInterest UncertaintyNature UncertaintySource "
            "UncertaintySourceKind evaluate_model select_outputs"
        ),
    },
    "uncertis.uq.modeling": {
        "uncertis.uq.modeling.benchmarks": (
            "FLOOD_INPUT_NAMES FLOOD_NOMINAL FLOOD_NOMINAL_STANDARD_DEVIATIONS "
            "FOUR_BRANCH_REFERENCE_PROBABILITY ISHIGAMI_FIRST_ORDER ISHIGAMI_TOTAL "
            "OSCILLATOR_INPUT_NAMES OSCILLATOR_REFERENCE_PROBABILITY "
            "RASTRIGIN_REFERENCE_PROBABILITY flood_cost flood_model flood_overflow "
            "four_branch four_branch_model ishigami ishigami_model oscillator "
            "oscillator_model rastrigin rastrigin_model"
        ),
        "uncertis.uq.modeling.copulas": (
            "ArchimedeanCopula ClaytonCopula Copula FrankCopula GaussianCopula "
            "GumbelCopula IndependenceCopula NearestCorrelation StudentTCopula "
            "frank_tau nearest_correlation_matrix"
        ),
        "uncertis.uq.modeling.fitting": (
            "CopulaFit GaussianCopulaFit JointInputFit archimedean_theta_from_tau "
            "fit_copula fit_gaussian_copula fit_joint_input kendall_tau "
            "kendall_to_latent_correlation normal_scores pseudo_observations "
            "spearman_to_latent_correlation"
        ),
        "uncertis.uq.modeling.inputs": (
            "ContinuousMarginal DiscreteMarginal IntegerCodedCategorical IntervalInput "
            "JointInput RandomInput gauss_hermite is_discrete_law nataf_correlation "
            "standard_normal_cdf standard_normal_quantile"
        ),
        "uncertis.uq.modeling.model": (
            "EvaluationBatch EvaluationCounter ModelFunction ProbabilisticModel"
        ),
        "uncertis.uq.modeling.random_field": "RandomFieldInput karhunen_loeve_inputs",
        "uncertis.uq.modeling.recorded_model": "RecordedModel",
        "uncertis.uq.modeling.tensor_inputs": "TensorCopula joint_input_from_density",
        "uncertis.uq.modeling.vines": (
            "CVineCopula DVineCopula PAIR_COPULA_FAMILIES PairCopula VineCopula "
            "VineCopulaFit VineEdge VineEdgeFit fit_vine_copula "
            "kendall_independence_p_value"
        ),
    },
    "uncertis.uq.monte_carlo": {
        "uncertis.uq.monte_carlo.approximate_control_variates": (
            "ACVAllocation ACVDesign acv_allocation acv_design acv_estimate"
        ),
        "uncertis.uq.monte_carlo.estimation": (
            "MonteCarloEstimate ProbabilityEstimate convergence_trace estimate_mean "
            "estimate_mean_streaming estimate_probability estimate_uniform_integral"
        ),
        "uncertis.uq.monte_carlo.limit_simulation": (
            "CLTSimulation RunningMeanPaths WeakLawPoint simulate_clt_distance "
            "simulate_running_means simulate_weak_law"
        ),
        "uncertis.uq.monte_carlo.multifidelity": (
            "InputSampler MFMCAllocation ModelFunction MultifidelityEstimate "
            "PilotStatistics mfmc_admissible mfmc_allocation mfmc_estimate "
            "mfmc_variance pilot_statistics select_mfmc_models"
        ),
        "uncertis.uq.monte_carlo.multilevel": (
            "LevelSampler LevelStatistics MultilevelResult "
            "adaptive_multilevel_monte_carlo convergence_rates multilevel_monte_carlo "
            "optimal_level_allocation"
        ),
        "uncertis.uq.monte_carlo.multilevel_blue": (
            "MLBLUEAllocation MultifidelityComparison MultifidelityComparisonRow "
            "compare_multifidelity_estimators mlblue_allocation mlblue_estimate "
            "mlblue_groups mlblue_variance"
        ),
        "uncertis.uq.monte_carlo.stein": (
            "ControlFunctionalResult ControlFunctionalWeightsResult "
            "KernelSteinDiscrepancy ZeroVarianceResult estimate_control_functional "
            "estimate_control_functional_weights estimate_zero_variance "
            "kernel_stein_discrepancy median_heuristic_length_scale stein_kernel "
            "stein_polynomial_controls"
        ),
        "uncertis.uq.monte_carlo.two_phase_importance": (
            "DefensiveMixture TwoPhaseImportanceResult check_selection_support "
            "defensive_mixture estimate_two_phase_importance two_phase_contribution"
        ),
        "uncertis.uq.monte_carlo.variance_reduction": (
            "ControlVariateResult CostedEstimate EfficiencyComparison "
            "ImportanceSamplingResult StratifiedEstimate allocate_stratified_budget "
            "compare_efficiency estimate_antithetic_uniform "
            "estimate_conditional_expectation estimate_control_variate "
            "estimate_importance_sampling estimate_stratified_uniform"
        ),
    },
    "uncertis.uq.propagation": {
        "uncertis.uq.propagation.certified": (
            "CertifiedBounds certify_mean certify_probability certify_quantile"
        ),
        "uncertis.uq.propagation.forward": (
            "OutputSummary PropagationResult expectation_by_quadrature "
            "propagate_samples"
        ),
        "uncertis.uq.propagation.margins": (
            "ComplianceProbability ContingencyBudget ContingencyLevel MarginAssessment "
            "MarginSide Milestone MilestoneAssessment MilestoneFlag "
            "PerformanceAssessment Requirement TechnicalPerformanceMeasure "
            "allocation_margin_fraction apply_contingency compliance_probability "
            "confidence_of_contingency contingency_for_confidence "
            "convert_margin_fraction quantify_margin quantify_margin_mixed"
        ),
        "uncertis.uq.propagation.mixed": (
            "EpistemicStatistic MixedPropagationResult ProbabilityBox "
            "nested_propagation"
        ),
        "uncertis.uq.propagation.regions": "EventRegion EventRegions certify_regions",
        "uncertis.uq.propagation.streamed_study": "StreamedOutput StreamedPropagation",
        "uncertis.uq.propagation.streaming": "propagate_streaming",
        "uncertis.uq.propagation.study": (
            "DESIGNS OutputDistribution PropagationStudy QuantileInterval "
            "compare_designs make_design order_statistic_interval propagate "
            "replicate_interval summarize"
        ),
        "uncertis.uq.propagation.tensor_certified": (
            "CertifiedResponse CertifiedValue ErrorBudget ErrorPart certify_response "
            "response_from_coefficients"
        ),
        "uncertis.uq.propagation.tolerance": (
            "NormalToleranceBound NormalToleranceInterval NormalityPrice "
            "normal_tolerance_bound normal_tolerance_factor normal_tolerance_interval "
            "normal_tolerance_sample_size normality_price"
        ),
        "uncertis.uq.propagation.wilks": (
            "WilksBound WilksRank WilksToleranceInterval wilks_bound wilks_rank "
            "wilks_sample_size wilks_tolerance_interval"
        ),
    },
    "uncertis.uq.sampling": {
        "uncertis.uq.sampling.designs": (
            "HALTON_MAX_DIMENSION SOBOL_MAX_DIMENSION SamplingDesign "
            "SobolBalanceWarning halton iman_conover latin_hypercube maximin_criterion "
            "maximin_latin_hypercube monte_carlo_design radical_inverse sobol "
            "star_discrepancy_bound"
        ),
        "uncertis.uq.sampling.lattice": (
            "LatticeRule cbc_generating_vector korobov_generating_vector "
            "korobov_vector lattice_squared_error rank1_lattice"
        ),
        "uncertis.uq.sampling.randomized_integration": (
            "RQMCResult RQMC_METHODS median_random_lattice rqmc_mean rqmc_median"
        ),
    },
    "uncertis.uq.sensitivity": {
        "uncertis.uq.sensitivity._sobol_estimators": "SOBOL_ESTIMATORS",
        "uncertis.uq.sensitivity.active_subspace": (
            "ActiveSubspaceResult active_subspace active_subspace_from_gradients"
        ),
        "uncertis.uq.sensitivity.analysis": (
            "LocalSensitivityResult SensitivityDecision SobolResult "
            "central_difference_gradient estimate_sobol_indices"
        ),
        "uncertis.uq.sensitivity.derivative_based": "DGSMResult dgsm poincare_constant",
        "uncertis.uq.sensitivity.fast": (
            "FastResult RBDFastResult fast_analysis fast_frequencies fast_indices "
            "fast_sample_size rbd_fast_analysis rbd_fast_indices"
        ),
        "uncertis.uq.sensitivity.given_data": (
            "GivenDataSensitivityResult given_data_first_order"
        ),
        "uncertis.uq.sensitivity.hsic": "HSICResult hsic_indices model_hsic_indices",
        "uncertis.uq.sensitivity.kernel_indices": (
            "KernelSobolResult kernel_sobol_indices model_kernel_sobol_indices"
        ),
        "uncertis.uq.sensitivity.model_based": (
            "IndexInterval ModelSobolResult MorrisResult MultiQuantitySobolResult "
            "morris_screening sobol_analysis sobol_analysis_all"
        ),
        "uncertis.uq.sensitivity.moment_independent": (
            "BorgonovoResult PawnResult borgonovo_delta pawn_indices"
        ),
        "uncertis.uq.sensitivity.rank_based": (
            "ChatterjeeResult RankSobolResult chatterjee_indices chatterjee_xi "
            "model_rank_sobol_indices rank_sobol_indices"
        ),
        "uncertis.uq.sensitivity.regression_based": (
            "RegressionSensitivityResult model_regression_sensitivity "
            "regression_sensitivity"
        ),
        "uncertis.uq.sensitivity.shapley": (
            "ShapleyResult exact_shapley_values linear_gaussian_shapley shapley_effects"
        ),
        "uncertis.uq.sensitivity.stochastic": (
            "StochasticSobolResult stochastic_sobol_indices"
        ),
        "uncertis.uq.sensitivity.taylor": (
            "TaylorImportanceResult quadratic_sum_importance taylor_importance_factors"
        ),
        "uncertis.uq.sensitivity.tornado": (
            "TornadoBar TornadoResult tornado_analysis tornado_function"
        ),
    },
    "uncertis.uq.surrogates": {
        "uncertis.uq.surrogates.adapter": (
            "ProbabilisticSurrogate Surrogate SurrogateFactory SurrogateModel "
            "surrogate_probabilistic_model"
        ),
        "uncertis.uq.surrogates.bayesian_quadrature": (
            "BayesianQuadratureResult GaussianMeasure QuadratureMeasure UniformMeasure "
            "bayesian_quadrature kernel_double_integral kernel_mean"
        ),
        "uncertis.uq.surrogates.ensemble": (
            "DeepEnsemble DeepEnsemblePrediction fit_deep_ensemble "
            "fit_deep_ensemble_to_model"
        ),
        "uncertis.uq.surrogates.gaussian_process": (
            "GaussianProcessConditioningWarning GaussianProcessFactory "
            "GaussianProcessHyperparameters GaussianProcessJitterWarning "
            "GaussianProcessLOO GaussianProcessRegression "
            "GaussianProcessRegularization KERNELS fit_gaussian_process "
            "fit_gaussian_process_to_model gaussian_process_log_marginal_likelihood "
            "gaussian_process_log_parameter_bounds kernel_value"
        ),
        "uncertis.uq.surrogates.gp_advanced": (
            "DerivativeGaussianProcess DerivativeKernelBlocks GradientPrediction "
            "HeteroscedasticGaussianProcess Kernel KernelGaussianProcess "
            "LinearDifferentialOperator LinearKernel MultiOutputGaussianProcess "
            "OperatorGaussianProcess PeriodicKernel ProductKernel "
            "RationalQuadraticKernel SparseGPCost SparseGaussianProcess "
            "StationaryKernel SumKernel WhiteKernel derivative_kernel_blocks "
            "fit_derivative_gp fit_heteroscedastic_gp fit_kernel_gp "
            "fit_multi_output_gp fit_operator_gp fit_sparse_gp "
            "gaussian_process_gradient operator_covariances select_inducing_points "
            "sparse_gp_cost"
        ),
        "uncertis.uq.surrogates.gp_anomaly": (
            "ChannelSpec DetectionStudy FaultedSeries NominalModel ScoreSeries "
            "SlidingWindowGP SyntheticChannel batch_window_predict "
            "calibrate_cusum_threshold contaminate_values detection_study "
            "fit_nominal_model inject_fault orbital_kernel simulate_telemetry "
            "sliding_window_scores"
        ),
        "uncertis.uq.surrogates.gp_bayes": (
            "BayesianGPPrediction BayesianGPRegression EmulatorValidation GPHyperPrior "
            "GPSobolResult LaplaceGPClassifier StudentTProcessRegression "
            "WarpedGPRegression box_cox default_hyper_prior fit_bayesian_gp "
            "fit_laplace_gp_classifier fit_student_t_process fit_warped_gp "
            "gp_predictive_moments gp_sobol_posterior inverse_box_cox sobol_estimates "
            "student_t_process_log_marginal_likelihood validate_emulator_moments "
            "validate_gp_emulator"
        ),
        "uncertis.uq.surrogates.latent_force": (
            "LatentForceChannel LatentForceLikelihood LatentForceModel "
            "LatentForcePrediction StateSpaceLatentForceFit "
            "StateSpaceLatentForceResult fit_latent_force_model "
            "fit_latent_force_state_space latent_force_log_likelihood "
            "latent_force_model lfm_force_covariance lfm_mean lfm_output_covariance "
            "mass_spring_damper_channel matern_state_space "
            "smooth_latent_force_state_space state_space_latent_force_log_likelihood"
        ),
        "uncertis.uq.surrogates.multifidelity": (
            "RecursiveCoKriging fit_recursive_cokriging "
            "gaussian_process_from_hyperparameters"
        ),
        "uncertis.uq.surrogates.neighbours": (
            "NeighbourProcess fit_neighbour_process neighbour_process"
        ),
        "uncertis.uq.surrogates.nonlinear_multifidelity": (
            "NargpPrediction NargpValidation NonlinearMultiFidelityGP fit_nargp "
            "nargp_kernel validate_nargp"
        ),
        "uncertis.uq.surrogates.pc_kriging": (
            "ChaosTrend KrigingLOO PCKriging PC_KRIGING_VARIANTS UniversalKriging "
            "fit_pc_kriging fit_universal_kriging pc_kriging_from_samples"
        ),
        "uncertis.uq.surrogates.physics_informed": (
            "DeepONet DeepONetDataset DeepONetFit HybridComparison HybridODEResult "
            "ModelScore PINNCondition PINNLossWeights PINNResult ResidualHybridModel "
            "SparseDistillation antiderivative_dataset antiderivative_exact "
            "compare_physics_ml_hybrid deeponet_relative_error "
            "distill_sparse_regression fit_deeponet fit_hybrid_ode fit_pinn_1d "
            "fit_residual_hybrid network_jet split_conformal_halfwidth"
        ),
        "uncertis.uq.surrogates.polynomial_chaos": (
            "BASES PolynomialChaosExpansion PolynomialChaosSobol SparseChaosCandidate "
            "SparseChaosSelection fit_polynomial_chaos hermite_orthonormal "
            "legendre_orthonormal multi_indices normalized_information_matrix "
            "polynomial_chaos_from_samples"
        ),
        "uncertis.uq.surrogates.reduced_order": (
            "DMDResult EDMDResult EnsembleSINDyResult FeatureDictionary "
            "OperatorInferenceResult PODBasis ROMTrajectory ReducedModel "
            "RegularizationSelection SINDyResult custom_dictionary eigen_general "
            "finite_difference_derivatives fit_dmd fit_edmd fit_ensemble_sindy "
            "fit_operator_inference fit_pod fit_sindy galerkin_reduced_model "
            "local_polynomial_derivatives polynomial_dictionary quadratic_features "
            "rbf_dictionary select_operator_inference_regularization"
        ),
        "uncertis.uq.surrogates.sparse_chaos": (
            "LeastAngleRegressionPath SPARSE_CHAOS_METHODS fit_sparse_polynomial_chaos "
            "least_angle_regression sparse_polynomial_chaos_from_samples"
        ),
        "uncertis.uq.surrogates.state_space_gp": (
            "StateSpaceGPPosterior StateSpaceKernel StateSpaceModel matern_kernel "
            "product_kernel semiseparable_gp_covariance "
            "semiseparable_gp_log_likelihood state_space_gp_log_likelihood "
            "state_space_gp_log_likelihood_gradient state_space_gp_posterior "
            "sum_kernel"
        ),
        "uncertis.uq.surrogates.stochastic_kriging": (
            "StochasticKriging fit_stochastic_kriging stochastic_kriging_from_summaries"
        ),
        "uncertis.uq.surrogates.tensor_train": (
            "TensorTrainSobol TensorTrainSurrogate fit_tensor_train"
        ),
    },
    "uncertis.uq.validation": {
        "uncertis.uq.validation.assessment": (
            "ExperimentAssessment ValidationAssessment ValidationCriterion "
            "assess_predictions assess_validation predict_at_conditions"
        ),
        "uncertis.uq.validation.calibration": (
            "CoverageAtLevel PitHistogram ReliabilityBin ReliabilityDiagram "
            "SharpnessSummary ensemble_pit interval_coverage pit_coverage "
            "pit_histogram pit_values reliability_diagram sharpness_summary"
        ),
        "uncertis.uq.validation.credibility": (
            "CredibilityRecord PredictionStatement VerificationEvidence"
        ),
        "uncertis.uq.validation.credibility_scale": (
            "CredibilityAssessment CredibilityFactor CredibilityLevel CredibilityScale "
            "CriticalityAssessment EvidenceSuggestion FactorScore ImprovementStep "
            "LevelCap LevelGap OverallStatement TargetProfile criticality_assessment "
            "criticality_matrix improvement_plan is_sufficient level_gaps "
            "nasa_cas_2008_scale nasa_std_7009b_scale pcmm_aggregate_triple pcmm_scale "
            "render_assessment render_gaps render_improvement_plan "
            "suggest_record_evidence uniform_profile weighted_evidence_review_level"
        ),
        "uncertis.uq.validation.discrepancy": "AdditiveGaussianDiscrepancy",
        "uncertis.uq.validation.functional_calibration": (
            "EmulatorValidation FieldBasis FieldEmulator FieldEmulatorPrediction "
            "FieldPrediction FunctionalCalibration ScalarComparison fit_field_basis "
            "gaussian_bump_basis"
        ),
        "uncertis.uq.validation.koh_emulator": (
            "IdentifiabilityReport KOHEmulatorCalibration KOHPrediction KOHResult "
            "LogNormalPrior"
        ),
        "uncertis.uq.validation.metrics": (
            "AsmeComparison BayesFactorResult MahalanobisResult "
            "ReliabilityMetricResult UPoolingResult ValidationAlternative area_metric "
            "asme_validation_comparison budget_standard_uncertainty "
            "interpret_log_bayes_factor mahalanobis_metric "
            "probability_integral_transform reliability_metric silverman_bandwidth "
            "u_pooling uniform_area validation_bayes_factor"
        ),
        "uncertis.uq.validation.model_averaging": (
            "ModelAveragedPrediction ModelWeights model_averaged_prediction "
            "pseudo_bma_weights stacking_weights"
        ),
        "uncertis.uq.validation.prediction": (
            "ComponentPrediction DiscrepancyAtCondition DiscrepancyEstimate "
            "DiscrepancyExtrapolation NumericalTreatment estimate_discrepancy "
            "predict_with_uncertainty_components"
        ),
        "uncertis.uq.validation.records": (
            "DomainCheck ValidationDomain ValidationExperiment"
        ),
        "uncertis.uq.validation.scoring": (
            "BrierDecomposition WeightedIntervalScore brier_decomposition brier_score "
            "crps_distribution crps_ensemble crps_exponential crps_logistic "
            "crps_lognormal crps_normal crps_quadrature crps_uniform "
            "dawid_sebastiani_score energy_score interval_score log_score pinball_loss "
            "reliability_bin_edges variogram_score weighted_interval_score"
        ),
        "uncertis.uq.validation.shift": (
            "TwoSamplePermutationResult WassersteinEstimate "
            "distribution_wasserstein_distance energy_distance energy_distance_test "
            "median_heuristic_bandwidth mmd_squared mmd_test "
            "normal_wasserstein_distance wasserstein_distance"
        ),
    },
    "uncertis.visualization": {
        "uncertis.visualization.foundation_plots": (
            "plot_bernoulli_pmf plot_categorical_pmf plot_characteristic_function "
            "plot_continuous_functions plot_efficiency_comparison plot_empirical_cdf "
            "plot_finite_measure plot_fitted_cdf plot_integer_pmf plot_joint_pmf "
            "plot_monte_carlo_convergence plot_normal_pdf plot_random_variable_pmf "
            "plot_refinement_convergence plot_waiting_count_pmfs"
        ),
        "uncertis.visualization.sensitivity_plots": (
            "plot_cobweb plot_input_scatter plot_tornado"
        ),
        "uncertis.visualization.theme": (
            "ChartPalette GRAPHITE PORCELAIN active_palette chart_theme save_figure"
        ),
    },
    "uncertis.workflow": {
        "uncertis.workflow.campaign": (
            "CampaignBudget CampaignBudgetError CampaignError CampaignEvent "
            "CampaignInputError CampaignIntegrityError CampaignLedger CampaignState "
            "CampaignTransitionError ExperimentCampaign ModelReference ModelRegistry "
            "Observation QCPolicy SCHEMA_VERSION TRANSITIONS"
        ),
        "uncertis.workflow.campaign_data": (
            "CAMPAIGN_DATA_REPORT_SCHEMA DataClaimError ManifestIngestError "
            "campaign_data_report campaign_data_report_json "
            "campaign_data_report_markdown"
        ),
        "uncertis.workflow.chain_holdout": (
            "ChainHoldout NoiseParameterCoverage chain_holdout noise_parameter_coverage"
        ),
        "uncertis.workflow.chain_inverse": (
            "ChainForwardModel ChainInverseProblem chain_inverse_problem "
            "chain_noise_covariance"
        ),
        "uncertis.workflow.chain_inverse_inputs": (
            "ChainInputInverse InputMonteCarlo InputPropagation InputReplicationStudy "
            "UncertainInput chain_input_inverse input_noise_covariance "
            "input_sensitivities"
        ),
        "uncertis.workflow.chaining": (
            "EmpiricalMarginal POSTERIOR_METHODS input_law_hash posterior_joint_input"
        ),
        "uncertis.workflow.inverse_study": (
            "InverseStageRecord InverseStudy ReportTable ResolutionResult "
            "SampleSummary SpectrumResult StudyComparison"
        ),
        "uncertis.workflow.laboratory_runs": (
            "LABORATORIES LaboratorySpec LaboratoryWorkflow"
        ),
        "uncertis.workflow.likelihood_adapter": (
            "CoverageStudy LikelihoodAdapter NoiseInferenceProblem NoiseMapEstimate "
            "coverage_study"
        ),
        "uncertis.workflow.measurement_report": (
            "CalibrationReport calibration_report round_to_uncertainty"
        ),
        "uncertis.workflow.mission": (
            "MissionAssessment MissionAssessmentResult MissionCost MissionReliability "
            "MissionUncertainty render_mission_report"
        ),
        "uncertis.workflow.source_inverse": (
            "SourceForwardModel SourceInverseProblem SourceInverseRun "
            "source_inverse_problem"
        ),
        "uncertis.workflow.studies": (
            "ExperimentalDesign ExperimentalStudy MeasurementStudy"
        ),
        "uncertis.workflow.study._core": "UQStudy",
        "uncertis.workflow.study._records": (
            "DesignPointAnalysis DesignRecommendation DiscrepancyAnalysis "
            "DiscrepancyStudyPrediction InformationSensitivity STAGE_STATUSES "
            "StageRecord TailAnalysis TargetedPropagation"
        ),
    },
    "uncertis.workflow.study": {
        "uncertis.workflow.study._core": "UQStudy",
        "uncertis.workflow.study._records": (
            "DesignPointAnalysis DesignRecommendation DiscrepancyAnalysis "
            "DiscrepancyStudyPrediction InformationSensitivity STAGE_STATUSES "
            "StageRecord TailAnalysis TargetedPropagation"
        ),
    },
}

#: Names that are functions of a package and modules of it at the same time.
SAME_AS_A_MODULE: Final[dict[str, frozenset[str]]] = {
    "uncertis.dynamics.reachability": frozenset({"safe_region"}),
    "uncertis.engineering.reliability": frozenset({"improved_cross_entropy"}),
    "uncertis.numerics.fractional": frozenset({"mittag_leffler"}),
    "uncertis.numerics.linalg": frozenset({"gmres", "minres", "minres_qlp"}),
    "uncertis.numerics.optimize": frozenset({"least_squares"}),
    "uncertis.numerics.verified": frozenset({"taylor_model"}),
    "uncertis.stats.causal": frozenset({"omitted_variable_bias", "synthetic_control"}),
    "uncertis.stats.information": frozenset({"description_length", "rate_distortion"}),
    "uncertis.stats.processes": frozenset({"first_passage"}),
    "uncertis.uq.sensitivity": frozenset({"active_subspace"}),
    "uncertis.uq.surrogates": frozenset({"bayesian_quadrature"}),
    "uncertis.workflow": frozenset({"chain_holdout"}),
}
