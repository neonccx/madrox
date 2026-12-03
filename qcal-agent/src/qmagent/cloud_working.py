"""Evidence-backed working settings, not final calibration certificates.

An experiment may continue with unchanged device settings even if its diagnostic
fit fails. New provisional settings must match a measured candidate or a usable
empirical fit; physical ranges are still enforced by CloudSession.
"""

import numpy as np
from scipy.signal import find_peaks


def add_working_decision(tool: str, result: dict, state: dict) -> None:
    valid = result.get("judgment", {}).get("acquisition", {}).get("status") == "passed"
    options = []

    def offer(parameters, evidence, frequency_step=0):
        if parameters and all(np.isfinite(value) for value in parameters.values()):
            tolerance = {name: max(abs(value)*1e-6, 1e-9) for name, value in parameters.items()}
            for name in parameters:
                if name.endswith("frequency_hz"):
                    tolerance[name] = max(1., frequency_step / 2)
            options.append({"parameters": parameters, "tolerance": tolerance,
                            "status": "provisional", "evidence": evidence})

    candidates = result.get("candidates", [])
    if valid and tool == 'sq.s21':
        # Lab policy: a significant interior response may seed fread even when
        # multi-mode assignment or linewidth sampling remains unresolved.
        eligible=[c for c in candidates if not c.get('edge_hit',True)
                  and c.get('prominence_snr',0)>=5 and np.isfinite(c.get('frequency_hz',np.nan))]
        # Offer every supported response, including ungrouped dips. A group
        # preference must never prevent an observed valley from being tried.
        eligible.sort(key=lambda c:(c.get('kind')!='dip',-c.get('prominence_snr',0)))
        for candidate in eligible:
            local=candidate.get('local_analysis',{})
            value=(local.get('fit_result',{}).get('readout_frequency_hz')
                   if local.get('frequency_reliable') else None) or candidate['frequency_hz']
            offer({'readout_frequency_hz':value},
                'measured S21 '+candidate.get('kind','response')+' '+candidate.get('candidate_id','')+
                '; dip-first priority, all eligible responses retained; provisional target assignment, not final readout acceptance',
                result.get('sampling_step_hz',0))
    if valid and tool == 'sq.s21_df' and result.get('frequency_reliable'):
        offer(result['fit_result'], 'paired nominal 0/1 readout-frequency scan; requires fresh IQ validation')
    if valid and tool == 'sq.spectroscopy':
        # Preserve usable local lines in a multi-response spectrum. Global
        # assignment ambiguity must not hide a numerically supported candidate.
        raw=result.get('raw_response_analysis',result)
        for candidate in raw.get('candidates',[]):
            if candidate.get('edge_hit',True) or max(candidate.get('prominence_snr',0),candidate.get('phase_evidence',{}).get('phase_snr',0))<5:
                continue
            local=candidate.get('local_analysis',{})
            value=(local.get('fit_result',{}).get('drive_frequency_hz')
                   if local.get('frequency_reliable') else None) or candidate.get('frequency_hz')
            if value is not None:
                offer({'drive_frequency_hz':value},
                    'local measured spectral response '+candidate.get('candidate_id','')+
                    '; magnitude/phase joint support='+str(candidate.get('joint_support',False))+
                    '; global assignment may remain ambiguous; validate with new IQ',
                    raw.get('sampling_step_hz',result.get('sampling_step_hz',0)))
    unambiguous = not result.get("ambiguous", False)
    if valid and tool in {"sq.s21", "sq.spectroscopy"} and candidates and unambiguous:
        best = candidates[0]
        if not best.get("edge_hit", True):
            key = "readout_frequency_hz" if tool == "sq.s21" else "drive_frequency_hz"
            value = best.get("frequency_hz") if tool == "sq.s21" else best.get(key)
            offer({key: value}, "clear interior measured response; exact linewidth not required",
                  result.get("sampling_step_hz", 0))
    if valid and tool == "sq.s21_zpa2d" and result.get("grid"):
        points={(p['z_bias'],p['frequency_hz']):p for p in result['grid']}
        dips=[]
        for row in result.get('row_candidates',[]):
            if abs(row['z_bias']) <= 1e-12:
                continue
            for candidate in row.get('candidates',[]):
                if candidate.get('kind')!='dip' or candidate.get('edge_hit',True):
                    continue
                p=points.get((row['z_bias'],candidate['frequency_hz']))
                if p is not None:
                    depth=float(np.hypot(p['mean_i'],p['mean_q']))
                    if np.isfinite(depth):
                        dips.append((depth,row,candidate))
        # Preserve every resolved dip in a row: the deeper neighbor can be
        # a different, nearly stationary mode. Branch identity is a decision.
        anchor=state.get('readout_frequency_hz',0)
        branches=result.get('bias_response_summary',{}).get('branch_tracking',{}).get('branches',[])
        def branch_evidence(row,c):
            matches=[b for b in branches if any(abs(p['z_bias']-row['z_bias'])<1e-12 and
                abs(p['frequency_hz']-c['frequency_hz'])<1 for p in b.get('points',[]))]
            moving=[b for b in matches if b.get('curve_evidence',{}).get('supported') or b.get('status') in {'moving','structured_bias_dependence'}]
            if moving:return 0,moving
            if matches and all(b.get('status')=='static_at_resolution' for b in matches):return 2,matches
            return 1,matches

        low=min(r['z_bias'] for r in result['row_candidates']);high=max(r['z_bias'] for r in result['row_candidates'])
        def rank(entry):
            depth,row,c=entry;contrast=c.get('valley_contrast',{});priority,_=branch_evidence(row,c)
            if not contrast.get('reliable'):return (row['z_bias'] in (low,high),priority,1,abs(c['frequency_hz']-anchor),abs(row['z_bias']),depth)
            # Keep branch correspondence first when multiple resonances share the window.
            bucket=int(abs(c['frequency_hz']-anchor)/max(2*row.get('sampling_step_hz',1),1))
            return (row['z_bias'] in (low,high),priority,0,-contrast['normalized_depth'],-contrast['absolute_depth'],bucket)
        for depth,row,candidate in sorted(dips,key=rank):
            offer({'z_bias':row['z_bias'],'readout_frequency_hz':candidate['frequency_hz']},
                  'measured interior nonzero-ZPA dip '+candidate.get('candidate_id','')+
                  '; branch evidence='+str([dict(branch_id=b['branch_id'],status=b['status'],curve_supported=b.get('curve_evidence',{}).get('supported',False)) for b in branch_evidence(row,candidate)[1]])+'; magnitude='+str(depth)+'; local baseline contrast='+str(candidate.get('valley_contrast',{}))+'; multiple dips per row retained; verify S21-to-ZPA branch identity, not just minimum depth',
                  row.get('sampling_step_hz',0))
    if valid and (tool == "sq.s21_power2d" or (tool == "sq.s21_zpa2d" and not result.get("grid"))):
        row_key, parameter = (("readout_amplitude", "readout_amplitude")
                              if tool == "sq.s21_power2d" else ("z_bias", "z_bias"))
        rows = sorted(result.get("row_candidates", []), key=lambda row: abs(row[row_key] - state.get(parameter, row[row_key])))
        for row in rows[:16]:
            peaks = row.get("candidates", [])
            if peaks and not row.get("ambiguous") and not peaks[0].get("edge_hit", True):
                offer({parameter: row[row_key], "readout_frequency_hz": peaks[0]["frequency_hz"]},
                      "measured row/branch, not an optimal power or sweet-spot claim",
                      row.get("sampling_step_hz", 0))
    curve = result.get("curve", {})
    if valid and tool == "sq.piamp" and result.get("response_detected"):
        amplitudes = np.asarray(curve.get("amplitude", []))
        population = np.asarray(curve.get("nominal_excited_probability", []))
        if len(population) >= 5 and len(amplitudes) == len(population):
            peaks, _ = find_peaks(population, prominence=max(.05, .2 * float(np.ptp(population))))
            if len(peaks):
                offer({"pi_amplitude": float(amplitudes[peaks[0]])}, "first resolved Rabi population maximum")
    fit = result.get("fit_result", {})
    if valid and tool=='sq.piamp' and result.get('gate_response') and result.get('quality',{}).get('reliable'):
        offer({'pi_amplitude':fit['pi_amplitude']},
              'cosine fit of mean IQ projection, not a calibrated population; fresh downstream IQ required')
    if valid and tool=='sq.ramsey_df' and result.get('frequency_refinement',{}).get('validated'):
        offer({'drive_frequency_hz':fit['drive_frequency_hz']},
              'signed correction supported by measured drive-frequency and programmed-phase contrasts')
    fit_key = {"sq.t1": "t1_us", "sq.t2_echo": "t2_echo_us", "sq.ramsey_df": "t2_star_us"}.get(tool)
    if valid and fit_key and result.get("response_detected"):
        estimate = fit.get(fit_key)
        delays = curve.get("delay_us", result.get("quadratures", {}).get("delay_us", []))
        error = fit.get("standard_error", fit.get("t2_star_standard_error_us"))
        if (isinstance(estimate, (int, float)) and estimate > 0 and delays
                and max(delays) >= estimate / 10 and result.get("quality", {}).get("fit_r2", 0) >= .6
                and isinstance(error, (int, float)) and np.isfinite(error) and error <= estimate):
            offer({fit_key: estimate}, "usable approximate decay estimate; incomplete coverage/precision recorded")
            if tool=='sq.ramsey_df' and result.get('frequency_refinement',{}).get('validated'):
                offer({fit_key:estimate,'drive_frequency_hz':fit['drive_frequency_hz']},
                      'measured signed drive correction with separately provisional coherence estimate')
    result["working_decision"] = {
        "can_continue": bool(valid),
        "can_continue_with_existing_parameters": bool(valid),
        "options": options, "calibration_verified": False,
        "policy": "use a supported provisional option or retain existing settings; repeat only for unusable evidence or task need",
        "warning": "continue does not authorize extra paid jobs, bypass limits, or certify final calibration",
    }


def provisional_update_status(analysis: dict, updates: dict) -> dict:
    """All changed values must match ONE measured option, not mixed grid rows."""
    for option in analysis.get("working_decision", {}).get("options", []):
        parameters = option["parameters"]
        if set(updates) <= set(parameters) and all(
            np.isfinite(value) and abs(value - parameters[name]) <= option["tolerance"][name]
            for name, value in updates.items()
        ):
            return {name: {"status": "provisional", "evidence": option["evidence"],
                           "independently_verified": False} for name in updates}
    raise ValueError("没有与这些更新一致的可用证据；可保留现有参数继续诊断，不可编造新参数")
