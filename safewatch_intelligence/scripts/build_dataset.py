"""Build scenario-grouped synthetic train/val/frozen-test splits for SafeWatch Intelligence.

All generated records are honestly tagged as `synthetic_seed_example` or
`synthetic_scenario_variant`. Splits are grouped by `scenario_group` so
evaluation on `test_frozen.jsonl` tests generalization to unseen scenarios
rather than near-duplicate memorization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from safewatch_intelligence.schema import format_prompt, validate_triage_record

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# (category, scenario_group, split, report_text, severity, urgency, evidence_needed)
SCENARIO_SPECS: List[Tuple[str, str, str, str, str, str, List[str]]] = [
    # --- access_control_fault ---
    ("access_control_fault", "acf_badge_reader_a", "train", "A security operator reports that the north-wing badge reader is intermittently rejecting valid employee cards. No forced entry is observed.", "low", "routine_review", ["reader logs", "badge validation", "manual access procedure"]),
    ("access_control_fault", "acf_turnstile_sync", "train", "Lobby turnstile B failed to unlock after a valid scan during morning shift change. Staff used the adjacent attended gate.", "low", "routine_review", ["turnstile controller logs", "shift-change entry log", "maintenance ticket"]),
    ("access_control_fault", "acf_door_sensor_stuck", "train", "The loading-dock door contact sensor keeps reporting 'open' even though an operator visually confirmed the door is latched.", "low", "routine_review", ["door sensor telemetry", "physical latch inspection", "alarm panel log"]),
    ("access_control_fault", "acf_intercom_offline", "val", "The visitor intercom at Gate 2 is unresponsive, requiring manual sign-in at the guard desk. No unauthorized entry occurred.", "low", "routine_review", ["intercom power status", "visitor sign-in log", "it/security ticket"]),
    ("access_control_fault", "acf_lab_keypad_delay", "test_frozen", "A technician reports that the cleanroom keypad takes 15 seconds to register PINs, causing brief crowding outside the airlock.", "medium", "prompt_review", ["keypad firmware logs", "airlock access logs", "facilities inspection"]),
    ("access_control_fault", "acf_server_room_latch", "test_frozen", "The electromagnetic lock on Server Closet 3A did not engage automatically after closing; the door was manually secured.", "high", "immediate_human_verification", ["maglock power check", "door-close sensor log", "authorized guard verification"]),

    # --- blocked_egress ---
    ("blocked_egress", "be_pallet_corridor", "train", "Three wooden pallets were left in the east warehouse aisle, narrowing the marked emergency exit path.", "medium", "prompt_review", ["aisle clearance check", "pallet removal confirmation", "shift supervisor log"]),
    ("blocked_egress", "be_snow_drift_exit", "train", "Facilities reports that packed snow is partially obstructing the exterior swing of Emergency Exit D.", "high", "immediate_human_verification", ["exit door swing test", "snow-clearing dispatch", "exterior walkway check"]),
    ("blocked_egress", "be_cable_bundle_stair", "train", "Temporary contractor power cables are routed across the second-floor stairwell landing, creating a trip and egress obstruction.", "medium", "prompt_review", ["stairwell inspection", "contractor work permit", "cable rerouting status"]),
    ("blocked_egress", "be_chained_gate_yard", "val", "A perimeter muster-point gate was found secured with an unauthorized padlock during a daytime inspection.", "high", "immediate_human_verification", ["gate unlock confirmation", "padlock removal record", "site emergency procedure"]),
    ("blocked_egress", "be_forklift_parked_door", "test_frozen", "An unattended forklift is parked two feet in front of Fire Exit 4 in Bay C, preventing full door opening.", "high", "immediate_human_verification", ["exit clearance verification", "forklift operator log", "bay supervisor review"]),
    ("blocked_egress", "be_trash_bins_hall", "test_frozen", "Rolling waste bins were staged in the basement service corridor, leaving less than 24 inches of clear exit width.", "medium", "prompt_review", ["corridor width check", "bin relocation confirmation", "housekeeping schedule"]),

    # --- chemical_exposure_concern ---
    ("chemical_exposure_concern", "cec_solvent_fumes", "train", "Two technicians report a sharp solvent smell near the paint booth exhaust duct; ventilation fan status is unconfirmed.", "high", "immediate_human_verification", ["ventilation status", "safety data sheet", "area air check", "authorized responder assessment"]),
    ("chemical_exposure_concern", "cec_drum_residue", "train", "A small puddle of unidentified clear liquid was spotted beside a labeled acid-neutralizer drum in the chemical bay.", "high", "immediate_human_verification", ["liquid identity", "drum integrity check", "safety data sheet", "spill-kit readiness"]),
    ("chemical_exposure_concern", "cec_bleach_mix_concern", "train", "Janitorial staff reported mild eye irritation after using two cleaning agents in a poorly ventilated restroom.", "high", "immediate_human_verification", ["product identities", "safety data sheets", "affected staff assessment", "ventilation check"]),
    ("chemical_exposure_concern", "cec_coolant_mist", "val", "An operator noticed visible coolant mist escaping from CNC Machine 7 enclosure during high-speed milling.", "medium", "prompt_review", ["mist-collector status", "coolant safety data sheet", "machine enclosure inspection"]),
    ("chemical_exposure_concern", "cec_ammonia_odor_dock", "test_frozen", "A driver reports an ammonia-like odor near the refrigerated loading bay; no visible leak or injured person is reported.", "high", "immediate_human_verification", ["refrigeration telemetry", "gas-detector reading", "area evacuation status", "authorized responder assessment"]),
    ("chemical_exposure_concern", "cec_powder_spill_lab", "test_frozen", "Roughly 50 grams of white laboratory reagent spilled inside a fume hood with the sash lowered; no skin contact occurred.", "low", "routine_review", ["reagent identity", "fume hood airflow check", "cleanup log"]),

    # --- combined_facility_hazard ---
    ("combined_facility_hazard", "cfh_water_near_ups", "train", "Condensation from an overhead HVAC duct is dripping onto the top casing of a battery UPS cabinet.", "high", "immediate_human_verification", ["ups power isolation status", "hvac drain inspection", "electrical safety check"]),
    ("combined_facility_hazard", "cfh_oil_on_ramp", "train", "Hydraulic fluid leaked from a dock leveler onto a sloped concrete ramp used by pedestrians and pallet jacks.", "high", "immediate_human_verification", ["ramp closure status", "hydraulic leak source", "absorbent cleanup"]),
    ("combined_facility_hazard", "cfh_steam_near_lighting", "train", "A steam valve in the boiler corridor is venting vapor directly onto junction boxes and corridor lighting.", "high", "immediate_human_verification", ["steam isolation status", "electrical junction inspection", "corridor access restriction"]),
    ("combined_facility_hazard", "cfh_rain_intrusion_panel", "val", "Wind-driven rain entered through a damaged roof flashing above the warehouse main breaker room.", "high", "immediate_human_verification", ["breaker room moisture check", "electrical isolation status", "roof repair ticket"]),
    ("combined_facility_hazard", "cfh_heat_plus_solvent", "test_frozen", "Portable space heaters were placed within three feet of open flammable-adhesive containers in the assembly annex.", "critical", "emergency_response_protocol", ["heater shutoff confirmation", "flammable storage check", "fire-watch assessment"]),
    ("combined_facility_hazard", "cfh_debris_over_drain", "test_frozen", "Metal shavings and cutting oil have clogged a floor drain near an active 480V welding station, causing standing slicks.", "high", "immediate_human_verification", ["welding station status", "floor slip control", "drain clearing record"]),

    # --- electrical_hazard ---
    ("electrical_hazard", "eh_frayed_cord", "train", "An extension cord powering a portable fan has outer jacket damage exposing inner insulation, though no copper is visible.", "medium", "prompt_review", ["cord removal status", "equipment tag-out", "replacement record"]),
    ("electrical_hazard", "eh_warm_outlet", "train", "A breakroom wall outlet feels warm to the touch when a microwave is running; no smoke or tripped breaker is reported.", "medium", "prompt_review", ["appliance unplug status", "electrician inspection", "circuit load check"]),
    ("electrical_hazard", "eh_missing_panel_cover", "train", "A dead-front cover screw is missing on subpanel LP-2, leaving the hinged door slightly ajar in a utility closet.", "medium", "prompt_review", ["panel door security", "closet access status", "facilities repair"]),
    ("electrical_hazard", "eh_arcing_switch", "val", "A technician heard a brief crackling sound and saw a spark inside a motor disconnect switch during startup.", "high", "immediate_human_verification", ["lockout/tagout status", "switchgear inspection", "operator statement"]),
    ("electrical_hazard", "eh_gfci_trip_wash", "test_frozen", "The GFCI receptacle in the wash-down bay tripped twice within ten minutes while pressure-washing equipment.", "medium", "prompt_review", ["gfci test record", "washer cord inspection", "moisture intrusion check"]),
    ("electrical_hazard", "eh_exposed_conduit_pull", "test_frozen", "A ceiling junction box was left open with capped wire nuts hanging down after overnight lighting maintenance.", "low", "routine_review", ["junction box closure", "maintenance work order", "area height clearance"]),

    # --- equipment_anomaly ---
    ("equipment_anomaly", "ea_compressor_knock", "train", "Air Compressor 2 is producing an unusual metallic knocking sound during its pressure build cycle.", "medium", "prompt_review", ["compressor pressure logs", "maintenance inspection", "shutdown criteria"]),
    ("equipment_anomaly", "ea_conveyor_belt_drift", "train", "Sorting Conveyor 4 belt is tracking toward the left frame rail and rubbing against the side guide.", "medium", "prompt_review", ["belt alignment check", "conveyor stop status", "maintenance work order"]),
    ("equipment_anomaly", "ea_chiller_temp_rise", "train", "Process Chiller B outlet temperature drifted 4 degrees above setpoint over two hours with no fault code.", "low", "routine_review", ["chiller trend log", "coolant level check", "hvac technician review"]),
    ("equipment_anomaly", "ea_crane_brake_delay", "val", "An overhead bridge crane operator reports a half-second delay before the hoist brake engages on lowering.", "high", "immediate_human_verification", ["crane out-of-service tag", "brake inspection", "operator report"]),
    ("equipment_anomaly", "ea_boiler_gauge_stuck", "test_frozen", "The analog pressure gauge on Boiler 1 appears frozen at 12 psi while digital telemetry reads 18 psi.", "medium", "prompt_review", ["dual-gauge calibration check", "boiler safety relief status", "engineer review"]),
    ("equipment_anomaly", "ea_elevator_leveling", "test_frozen", "Freight Elevator 2 stopped two inches below the third-floor sill; passengers exited safely and doors functioned.", "medium", "prompt_review", ["elevator lockout status", "vendor service call", "floor-leveling log"]),

    # --- falling_object_near_miss ---
    ("falling_object_near_miss", "fonm_wrench_scaffold", "train", "A crescent wrench slipped from a second-tier scaffold plank and landed inside the barricaded drop zone; nobody was underneath.", "medium", "prompt_review", ["tool-lanyard compliance", "toe-board inspection", "barricade verification"]),
    ("falling_object_near_miss", "fonm_ceiling_tile", "train", "A water-stained acoustic ceiling tile fell onto an unoccupied conference table overnight.", "low", "routine_review", ["room closure status", "above-ceiling leak check", "tile replacement"]),
    ("falling_object_near_miss", "fonm_pallet_overhang", "train", "A shrink-wrapped carton slid off an upper rack beam into a closed aisle during put-away; no injury occurred.", "medium", "prompt_review", ["racking load check", "shrink-wrap integrity", "operator near-miss report"]),
    ("falling_object_near_miss", "fonm_sign_bracket", "val", "One mounting bolt on a hanging aisle sign sheared, leaving the sign tilted above a pedestrian walkway.", "high", "immediate_human_verification", ["walkway cordoning", "sign removal or securing", "bracket inspection"]),
    ("falling_object_near_miss", "fonm_pipe_clamp_loose", "test_frozen", "A 3-inch PVC conduit strap detached overhead, allowing the pipe to sag six inches above a storage rack.", "medium", "prompt_review", ["conduit support inspection", "area restriction status", "facilities repair"]),
    ("falling_object_near_miss", "fonm_carton_trolley", "test_frozen", "Top-stacked boxes tipped off a manual pushcart while crossing a threshold; no bystanders were nearby.", "low", "routine_review", ["load-height practice", "threshold condition", "worker statement"]),

    # --- fire_smoke_alarm ---
    ("fire_smoke_alarm", "fsa_duct_detector", "train", "A return-air duct smoke detector triggered a trouble/alarm signal on Roof Unit 3; no odor is reported inside.", "high", "immediate_human_verification", ["fire panel zone status", "rooftop visual check", "hvac shutdown status"]),
    ("fire_smoke_alarm", "fsa_breakroom_toaster", "train", "A local smoke alarm sounded in the second-floor kitchenette; staff report burnt toast and no active flames.", "medium", "prompt_review", ["alarm panel status", "visual confirmation", "ventilation clearance"]),
    ("fire_smoke_alarm", "fsa_pull_station_bump", "train", "A manual fire pull station in Corridor E was activated after a cart bumped its cover; no smoke or fire is visible.", "high", "immediate_human_verification", ["panel verification", "area walkthrough", "pull-station reset record"]),
    ("fire_smoke_alarm", "fsa_welding_bay_haze", "val", "Visible haze and a heat-detector pre-alarm occurred in Welding Bay 2 during cutting operations.", "high", "immediate_human_verification", ["hot-work permit status", "fire-watch verification", "smoke/heat detector log"]),
    ("fire_smoke_alarm", "fsa_battery_room_smoke", "test_frozen", "Multiple smoke sensors activated in the lithium-battery charging room with a faint acrid odor reported at the door.", "critical", "emergency_response_protocol", ["emergency-service dispatch status", "evacuation status", "fire panel readout", "thermal check by trained responders"]),
    ("fire_smoke_alarm", "fsa_garage_exhaust", "test_frozen", "Carbon monoxide and smoke pre-alarm triggered near the underground garage ramp during peak delivery arrivals.", "high", "immediate_human_verification", ["exhaust-fan status", "gas-sensor readings", "traffic-control check"]),

    # --- hazard_communication ---
    ("hazard_communication", "hc_unlabeled_spray", "train", "Two secondary spray bottles filled with blue liquid were found on a janitor cart without GHS labels.", "medium", "prompt_review", ["bottle contents identity", "label application", "custodial supervisor check"]),
    ("hazard_communication", "hc_faded_pipe_marker", "train", "Flow-direction and chemical-identity labels on the chilled-water and glycol lines in Mechanical Room 1 are peeling off.", "low", "routine_review", ["pipe-marking audit", "facilities relabeling ticket"]),
    ("hazard_communication", "hc_missing_sds_binder", "train", "The physical backup SDS binder at the receiving dock is missing sections for newly arrived degreasers.", "low", "routine_review", ["sds inventory check", "digital sds access", "receiving log"]),
    ("hazard_communication", "hc_wrong_nfpa_diamond", "val", "An outdoor storage shed displays an outdated NFPA placard that does not match current solvent inventory.", "medium", "prompt_review", ["current chemical inventory", "placard update", "ehs review"]),
    ("hazard_communication", "hc_foreign_label_drum", "test_frozen", "A newly delivered drum of industrial surfactant arrived with labels only in a non-local language and no English SDS.", "medium", "prompt_review", ["supplier sds request", "quarantine status", "receiving inspection"]),
    ("hazard_communication", "hc_damaged_corrosive_sign", "test_frozen", "The 'Corrosive — Eye Protection Required' sign at the battery-watering station fell off the wall.", "medium", "prompt_review", ["sign replacement", "ppe availability check", "station inspection"]),

    # --- heat_stress_concern ---
    ("heat_stress_concern", "hsc_foundry_fatigue", "train", "A worker near the curing oven reported headache and heavy sweating and was moved to an air-conditioned break area.", "high", "immediate_human_verification", ["trained responder assessment", "ambient temperature reading", "hydration/rest log"]),
    ("heat_stress_concern", "hsc_roof_crew_warning", "train", "Ambient roof-deck temperature reached 38C during afternoon HVAC servicing; crew requested scheduled cool-down rotations.", "medium", "prompt_review", ["heat-index reading", "work-rest schedule", "water availability"]),
    ("heat_stress_concern", "hsc_broken_cooling_fan", "train", "The spot-cooling blower in Packaging Line 3 stopped working while line temperatures are elevated.", "medium", "prompt_review", ["line temperature check", "fan repair or replacement", "operator rotation"]),
    ("heat_stress_concern", "hsc_boiler_suit_nausea", "val", "An employee wearing full chemical coveralls in a warm mechanical pit reported nausea and was assisted out.", "high", "immediate_human_verification", ["medical/first-aid assessment", "pit temperature", "site heat-response procedure"]),
    ("heat_stress_concern", "hsc_attic_contractor", "test_frozen", "A contractor working above the ceiling plenum reported lightheadedness and stopped work to hydrate.", "high", "immediate_human_verification", ["trained responder check", "plenum heat measurement", "contractor supervisor notification"]),
    ("heat_stress_concern", "hsc_water_cooler_empty", "test_frozen", "The hydration station in the outdoor lumber yard is empty during a high-heat advisory afternoon.", "medium", "prompt_review", ["water replenishment", "yard temperature check", "supervisor notification"]),

    # --- insufficient_information ---
    ("insufficient_information", "ii_vague_alert_ticket", "train", "An automated ticket says 'Something looks wrong near Building B' with no timestamp, sensor ID, or description.", "unknown", "human_context_check", ["reporter identity/context", "specific location", "observed hazard details"]),
    ("insufficient_information", "ii_shadow_on_cam", "train", "A brief dark shadow crossed Camera 02 at 02:14; no door alarm, motion follow-up, or physical check exists.", "unknown", "human_context_check", ["corroborating sensor logs", "camera playback context", "patrol verification"]),
    ("insufficient_information", "ii_cropped_photo", "train", "Someone uploaded a blurry close-up photo of a metal bracket with no caption, building name, or stated issue.", "unknown", "human_context_check", ["location of equipment", "reporter description", "visual inspection"]),
    ("insufficient_information", "ii_empty_radio_call", "val", "A radio transmission cut off after 'Hey, check bay...' and the caller has not yet responded to follow-up.", "unknown", "human_context_check", ["radio callback confirmation", "bay supervisor check", "nearest camera view"]),
    ("insufficient_information", "ii_person_near_fence", "test_frozen", "A person was seen walking along the public sidewalk outside the perimeter fence; no intrusion or damage is reported.", "unknown", "human_context_check", ["specific observed behavior", "perimeter sensor status", "reporter context"]),
    ("insufficient_information", "ii_missing_unit_report", "test_frozen", "A shift note reads 'Check pressure tomorrow' without naming a machine, line, or abnormal reading.", "unknown", "human_context_check", ["target equipment id", "author clarification", "baseline pressure reading"]),

    # --- machine_safeguarding ---
    ("machine_safeguarding", "ms_interlock_bypass_suspect", "train", "An operator noticed the safety interlock gate on Palletizer 1 does not pause the cycle when opened slightly.", "critical", "emergency_response_protocol", ["immediate machine stop/lockout", "interlock switch test", "safety engineer inspection"]),
    ("machine_safeguarding", "ms_missing_belt_guard", "train", "A sheet-metal guard covering a V-belt drive on Exhaust Fan 4 was found resting on the floor beside the unit.", "high", "immediate_human_verification", ["lockout/tagout status", "guard reinstallation", "maintenance log"]),
    ("machine_safeguarding", "ms_light_curtain_aligned", "train", "The optical light curtain on Press 2 occasionally faults yellow when vibrating, halting the press safely.", "low", "routine_review", ["light-curtain alignment check", "fault log", "maintenance ticket"]),
    ("machine_safeguarding", "ms_lathe_chuck_shield", "val", "The clear polycarbonate chuck shield on Manual Lathe 3 is cracked and obscures the operator's view.", "medium", "prompt_review", ["shield replacement", "machine availability status", "operator inspection"]),
    ("machine_safeguarding", "ms_estop_label_worn", "test_frozen", "The emergency-stop mushroom button on Conveyor 1 functions when tested, but its yellow collar and label are missing.", "low", "routine_review", ["estop function log", "label/collar replacement", "shift inspection"]),
    ("machine_safeguarding", "ms_robot_cell_latch", "test_frozen", "The perimeter gate latch on Robotic Weld Cell 2 sticks, allowing the gate to bounce open while the cell is in standby.", "high", "immediate_human_verification", ["cell lockout verification", "gate interlock test", "robotics maintenance ticket"]),

    # --- medical_emergency_report ---
    ("medical_emergency_report", "mer_chest_pain_office", "train", "An employee in Suite 402 reported sudden chest pain and shortness of breath; 911 has been called.", "critical", "emergency_response_protocol", ["emergency-service dispatch status", "trained responder on-site", "building access for EMS"]),
    ("medical_emergency_report", "mer_seizure_warehouse", "train", "A worker in Shipping Zone B is experiencing a suspected seizure; coworkers cleared the area and called emergency services.", "critical", "emergency_response_protocol", ["ems arrival status", "first-aid responder log", "incident timeline"]),
    ("medical_emergency_report", "mer_severe_bleeding_shop", "train", "A machinist sustained a deep forearm laceration; bleeding is being controlled with pressure while EMS is en route.", "critical", "emergency_response_protocol", ["ems dispatch status", "trained responder care", "equipment shutdown status"]),
    ("medical_emergency_report", "mer_allergic_reaction", "val", "A visitor in the cafeteria developed facial swelling and difficulty breathing after eating; an EpiPen was requested.", "critical", "emergency_response_protocol", ["ems status", "aed/epipen responder log", "timeline of symptoms"]),
    ("medical_emergency_report", "mer_unresponsive_stairwell", "test_frozen", "Security found an unresponsive individual on the 3rd-floor stairwell landing and initiated emergency medical dispatch.", "critical", "emergency_response_protocol", ["ems dispatch confirmation", "trained responder assessment", "scene access log"]),
    ("medical_emergency_report", "mer_head_impact_fall", "test_frozen", "A contractor fell from a 6-foot stepladder and is conscious but disoriented; emergency medical response was requested.", "critical", "emergency_response_protocol", ["ems status", "spinal/head precaution log", "ladder inspection"]),

    # --- minor_injury ---
    ("minor_injury", "mi_paper_cut_office", "train", "An administrative assistant got a minor finger cut from a metal binder clip; washed and bandaged with no further care needed.", "low", "routine_review", ["first-aid log", "worker confirmation"]),
    ("minor_injury", "mi_bruised_shin_cart", "train", "A stock clerk bumped their shin against a parked flatbed cart, resulting in a small bruise; declined medical evaluation.", "low", "routine_review", ["incident record", "cart parking location", "worker follow-up"]),
    ("minor_injury", "mi_minor_splinter", "train", "A carpenter received a small wood splinter in the palm while wearing worn gloves; removed by onsite first-aid responder.", "low", "routine_review", ["first-aid record", "glove replacement check", "incident log"]),
    ("minor_injury", "mi_minor_burn_kitchen", "val", "A cafeteria cook touched a warm pan edge, causing a small red mark on the wrist; cooled under water and bandaged.", "low", "routine_review", ["first-aid log", "ppe/pot-holder check", "supervisor note"]),
    ("minor_injury", "mi_strained_wrist_box", "test_frozen", "A packer reported mild wrist soreness after lifting a 20-lb carton; iced the wrist and was assigned light duty.", "low", "routine_review", ["incident record", "ergonomic review", "worker follow-up"]),
    ("minor_injury", "mi_abrasion_door", "test_frozen", "A technician scraped a knuckle against a metal cabinet frame; cleaned with antiseptic wipe and resumed work.", "low", "routine_review", ["first-aid record", "cabinet edge check"]),

    # --- restricted_area_access ---
    ("restricted_area_access", "raa_tailgate_server", "train", "A visitor without an escort badge followed an employee through the badge-controlled data center door.", "high", "immediate_human_verification", ["badge/access log", "escort verification", "visitor sign-in status"]),
    ("restricted_area_access", "raa_roof_hatch_open", "train", "Roof-hatch contact alarm activated at 16:40; no roof work permit is listed on the daily schedule.", "high", "immediate_human_verification", ["work-permit log", "camera/patrol check", "hatch inspection"]),
    ("restricted_area_access", "raa_substation_gate", "train", "An unauthorized contractor vehicle parked inside the fenced high-voltage substation apron.", "high", "immediate_human_verification", ["contractor authorization", "substation clearance check", "escort log"]),
    ("restricted_area_access", "raa_lab_bio_door", "val", "An unbadged delivery driver entered the BSL-1 laboratory corridor looking for a signature.", "medium", "prompt_review", ["delivery log", "corridor signage check", "lab supervisor notification"]),
    ("restricted_area_access", "raa_cleanroom_gowning", "test_frozen", "A maintenance worker entered the cleanroom airlock without cleanroom garments while troubleshooting an exhaust fan.", "medium", "prompt_review", ["work order status", "cleanroom protocol review", "contamination check"]),
    ("restricted_area_access", "raa_crane_yard_ped", "test_frozen", "A person without high-visibility vest or hard hat walked into the active overhead-crane staging yard.", "high", "immediate_human_verification", ["yard-gate control", "crane pause confirmation", "authorization status"]),

    # --- slip_trip_fall ---
    ("slip_trip_fall", "stf_coffee_spill_stairs", "train", "A large coffee spill was reported on the main lobby stairs; cones have not yet been placed.", "medium", "prompt_review", ["spill cleanup status", "warning-cone placement", "stair inspection"]),
    ("slip_trip_fall", "stf_icy_sidewalk", "train", "Black ice formed near the north employee entrance; one employee slipped without falling.", "high", "immediate_human_verification", ["de-icing dispatch", "warning signage", "walkway inspection"]),
    ("slip_trip_fall", "stf_curled_mat", "train", "The rubber entrance mat at Dock 1 has a curled corner that caused a driver to stumble; no injury occurred.", "medium", "prompt_review", ["mat replacement/removal", "driver statement", "dock lighting check"]),
    ("slip_trip_fall", "stf_oil_spot_garage", "val", "A visitor slipped on an oil spot in Parking Level P2 and scraped a knee; first aid was offered.", "medium", "prompt_review", ["spill cleanup", "first-aid log", "visitor statement"]),
    ("slip_trip_fall", "stf_uneven_paver", "test_frozen", "A sunken concrete paver outside the cafeteria patio created a 1-inch lip where a staff member tripped without injury.", "medium", "prompt_review", ["paver marking/cone", "facilities repair ticket", "incident log"]),
    ("slip_trip_fall", "stf_hose_across_walk", "test_frozen", "A wash-down hose was left coiled across the pedestrian walkway in Bay 2 after cleaning.", "medium", "prompt_review", ["hose removal", "housekeeping check", "walkway inspection"]),

    # --- system_or_camera_fault ---
    ("system_or_camera_fault", "scf_nvr_disk_warn", "train", "NVR-02 reported a degraded RAID disk warning; video recording continues on redundant drives.", "low", "routine_review", ["nvr health logs", "disk replacement ticket", "retention status"]),
    ("system_or_camera_fault", "scf_ptz_preset_drift", "train", "PTZ Camera 02 at North Gate is pointing at a wall instead of its home preset after a power blink.", "low", "routine_review", ["ptz calibration log", "power-backup status", "live feed check"]),
    ("system_or_camera_fault", "scf_badge_sync_lag", "train", "Access-control database sync to Gate 3 controller lagged by 12 minutes; cached badges remained active.", "low", "routine_review", ["sync service logs", "network latency check", "gate controller status"]),
    ("system_or_camera_fault", "scf_all_cams_vlan_drop", "val", "Four perimeter cameras on VLAN 40 went offline simultaneously; local switch port lights are dark.", "high", "immediate_human_verification", ["switch power/poe check", "patrol coverage", "network incident ticket"]),
    ("system_or_camera_fault", "scf_ir_illuminator_out", "test_frozen", "Camera 04 night-vision IR illuminator failed, leaving the rear parking corner too dark for clear monitoring.", "medium", "prompt_review", ["camera hardware check", "yard lighting status", "maintenance ticket"]),
    ("system_or_camera_fault", "scf_clock_skew_logs", "test_frozen", "Audit timestamps on Edge Node 5 are skewed by 4 minutes compared to NTP master.", "low", "routine_review", ["ntp sync status", "node system logs"]),

    # --- unverified_event ---
    ("unverified_event", "ue_distant_alarm", "train", "A night guard heard a faint siren-like tone from the neighboring industrial lot for 10 seconds; site panels show normal.", "unknown", "human_context_check", ["site alarm panel check", "neighboring-lot context", "guard patrol log"]),
    ("unverified_event", "ue_rumor_spill", "train", "A third-hand message claims someone saw a spill in Building C, but no area staff can confirm location or substance.", "unknown", "human_context_check", ["building c walkthrough", "original reporter account", "facilities check"]),
    ("unverified_event", "ue_flicker_sensor", "train", "A vibration sensor on Pump 9 spiked once for 0.2 seconds and returned to baseline with no audible change.", "unknown", "human_context_check", ["sensor health check", "pump telemetry trend", "operator observation"]),
    ("unverified_event", "ue_smell_outside", "val", "Receptionists noticed a brief burnt-rubber smell near the front doors when a truck passed; no indoor source found.", "unknown", "human_context_check", ["indoor hvac/electrical check", "outdoor traffic context", "air check"]),
    ("unverified_event", "ue_thud_loading_bay", "test_frozen", "A clerk heard a dull thud behind closed Dock Door 6; the door is locked from outside and no alarm triggered.", "unknown", "human_context_check", ["dock exterior check", "door sensor status", "witness account"]),
    ("unverified_event", "ue_unconfirmed_spark", "test_frozen", "A visitor thought they saw a flash near the roof parapet during a thunderstorm; no power outage or alarm occurred.", "unknown", "human_context_check", ["weather/lightning context", "roof electrical check", "power quality log"]),

    # --- vehicle_pedestrian_separation ---
    ("vehicle_pedestrian_separation", "vps_blind_corner_mirror", "train", "The convex safety mirror at the Aisle 5 forklift intersection is cracked, reducing visibility for pedestrians.", "medium", "prompt_review", ["mirror replacement", "intersection signage", "traffic-management check"]),
    ("vehicle_pedestrian_separation", "vps_dock_cone_missing", "train", "Wheel chocks and pedestrian barrier cones were missing at Loading Bay 3 while a trailer was staged.", "high", "immediate_human_verification", ["wheel-chock placement", "dock lock status", "bay supervisor check"]),
    ("vehicle_pedestrian_separation", "vps_forklift_horn_fail", "train", "A reach-truck operator reported that the backup horn is intermittent during reverse travel.", "high", "immediate_human_verification", ["truck tag-out status", "horn repair ticket", "pre-shift inspection log"]),
    ("vehicle_pedestrian_separation", "vps_crosswalk_glare", "val", "Morning sun glare and faded paint make the yard crosswalk hard for delivery vans to see.", "medium", "prompt_review", ["crosswalk repainting", "temporary signage", "yard speed-limit check"]),
    ("vehicle_pedestrian_separation", "vps_ped_in_agv_lane", "test_frozen", "A visitor walked inside the marked autonomous-tugger lane in Assembly Hall 1; the tugger halted automatically.", "medium", "prompt_review", ["visitor escort status", "lane barrier/signage", "agv stop log"]),
    ("vehicle_pedestrian_separation", "vps_delivery_van_speed", "test_frozen", "A courier van was observed exceeding the 10-mph courtyard speed limit near the employee walkway.", "medium", "prompt_review", ["gate speed signage", "courier company notification", "security observation log"]),
]


def make_row(
    idx: int,
    source_type: str,
    category: str,
    scenario_group: str,
    split: str,
    report_text: str,
    severity: str,
    urgency: str,
    evidence_needed: List[str],
) -> Dict[str, Any]:
    labels = {
        "category": category,
        "severity": severity,
        "urgency": urgency,
        "evidence_needed": evidence_needed,
        "human_review_required": True,
    }
    ok, errors = validate_triage_record(labels)
    if not ok:
        raise ValueError(f"Invalid spec {scenario_group}: {errors}")

    return {
        "id": f"SWI-SYN-{idx:03d}",
        "source_type": source_type,
        "scenario_group": scenario_group,
        "split": split,
        "prompt": format_prompt(report_text),
        "completion": json.dumps(labels, ensure_ascii=False),
        "labels": labels,
    }


def main() -> None:
    seed_path = DATA_DIR / "seed_examples.jsonl"
    seed_rows = [
        json.loads(line)
        for line in seed_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    all_rows: List[Dict[str, Any]] = []
    # Include the 20 seed examples in train with unique scenario groups.
    for row in seed_rows:
        enriched = dict(row)
        enriched["scenario_group"] = f"seed_{row['id'].lower()}"
        enriched["split"] = "train"
        all_rows.append(enriched)

    for idx, spec in enumerate(SCENARIO_SPECS, start=1):
        category, scenario_group, split, report_text, severity, urgency, evidence = spec
        all_rows.append(
            make_row(
                idx=idx,
                source_type="synthetic_scenario_variant",
                category=category,
                scenario_group=scenario_group,
                split=split,
                report_text=report_text,
                severity=severity,
                urgency=urgency,
                evidence_needed=evidence,
            )
        )

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test_frozen": []}
    for row in all_rows:
        splits[row["split"]].append(row)

    # Verify zero scenario_group overlap across splits
    train_groups = {r["scenario_group"] for r in splits["train"]}
    val_groups = {r["scenario_group"] for r in splits["val"]}
    test_groups = {r["scenario_group"] for r in splits["test_frozen"]}
    assert not (train_groups & val_groups), "Leakage between train and val!"
    assert not (train_groups & test_groups), "Leakage between train and test_frozen!"
    assert not (val_groups & test_groups), "Leakage between val and test_frozen!"

    for split_name, rows in splits.items():
        out_path = DATA_DIR / f"{split_name}.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {out_path.name}: {len(rows)} rows")

    all_path = DATA_DIR / "dataset_all.jsonl"
    all_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {all_path.name}: {len(all_rows)} total rows (0 scenario leakage)")


if __name__ == "__main__":
    main()
