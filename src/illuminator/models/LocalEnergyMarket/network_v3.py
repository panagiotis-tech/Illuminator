import logging

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
from illuminator.builder import ModelConstructor
from illuminator.builder.model import SimulatorType

logger = logging.getLogger(__name__)

# public charger connection (~140 A, well above a 22 kW charger)
CHARGER_STUB_TYPE, CHARGER_STUB_KM = 'NAYY 4x50', 0.02

# the network limits themselves are parameters (v_lower_limit_pu, v_upper_limit_pu, max_loading_pct)
VOLTAGE_MARGIN_PU = 0.005
# predicted violation (beyond the priced limits) still accepted when the price rounds stop
VOLTAGE_TOLERANCE_PU = 0.001
LOADING_TOLERANCE_PCT = 0.5
LOADING_MARGIN_PCT = 1.5     # prices act at max_loading_pct - margin, in both directions
MAX_PRICE_ROUNDS = 99        # price updates per step at most
# adaptive price step (adaptive_price_step=True), per limit and step: x STEP_GROW while its violation shrinks
# by less than STALL_RATIO per round (slow response), x STEP_SHRINK when it changes sign under a
# price (overshoot), kept within [STEP_MIN, STEP_MAX] x the base step. A violation that changes by less than
# NO_RESPONSE_RATIO for STALL_ROUNDS rounds in a row has no flexibility left: its price is frozen and the
# violation is left as it is (it no longer holds up the rounds; the power flow reports it)
STEP_GROW, STEP_SHRINK, STALL_RATIO = 2.0, 0.5, 0.9
STEP_MIN, STEP_MAX = 1e-2, 1e6
NO_RESPONSE_RATIO, STALL_ROUNDS = 0.01, 3

# network topologies: 'vorstadtnetz' (default) or 'landnetz'.
TOPOLOGIES = {'vorstadtnetz': pn.create_kerber_vorstadtnetz_kabel_1,
              'landnetz': pn.create_kerber_landnetz_freileitung_1}
# MV/LV transformer rating (MVA) per topology
TRAFO_SN_MVA_VORSTADTNETZ = 0.25    # Kerber Vorstadtnetz: 0.63
TRAFO_SN_MVA_LANDNETZ = 0.012       # Kerber Landnetz: 0.16
TRAFO_SN_MVA = {'vorstadtnetz': TRAFO_SN_MVA_VORSTADTNETZ, 'landnetz': TRAFO_SN_MVA_LANDNETZ}


def read_profiles(path, start_time=None):
    """
    Read a profile CSV from the row of `start_time` on, so that row 0 is simulation step 0.

    Same function as in agent_v3.py, kept here so this model does not import the Agent module.

    Parameters
    ----------
    path : str
        CSV with a title line, then a 'time' column and one column per profile, one row per step.
    start_time : str or None
        Simulation start ('YYYY-MM-DD HH:MM:SS'); None = the file starts at the simulation start.

    Returns
    -------
    pandas.DataFrame
        The profiles from `start_time` on, with a fresh 0-based index.
    """
    df = pd.read_csv(path, skiprows=1)
    if start_time is None:
        return df
    rows = df.index[df['time'] == start_time]
    if not len(rows):
        raise ValueError(f"{path}: no row at start_time {start_time}")
    return df.iloc[rows[0]:].reset_index(drop=True)


def build_net(topology, trafo_sn_mva=None, slack_vm_pu=1.0):
    """Kerber network of `topology` without its constant loads (agents and background consumers set theirs),
    with the transformer rating (None = TRAFO_SN_MVA of the topology) and the slack voltage (p.u.)."""
    net = TOPOLOGIES[topology]()
    # set the loads to zero, so the agents and background consumers set them; the power flow runs with them
    net.load[['p_mw', 'q_mvar']] = 0.0
    # set the transformer rating and the slack voltage (MV bus)
    net.trafo['sn_mva'] = trafo_sn_mva or TRAFO_SN_MVA[topology]
    net.ext_grid['vm_pu'] = slack_vm_pu
    return net


class Network(ModelConstructor):
    """
    LV distribution network (see build_net), with its own constant loads zeroed: agents and background
    consumers set the loads.
    - topology='vorstadtnetz' (default): pandapower create_kerber_vorstadtnetz_kabel_1, ten cable feeders
      with load buses 'loadbus_<feeder>_<n>' (feeder 1-10), transformer TRAFO_SN_MVA_VORSTADTNETZ.
    - topology='landnetz': pandapower create_kerber_landnetz_freileitung_1, one overhead line feeder
      with 13 load buses bus_1_1..bus_1_13 (21 m spans), transformer TRAFO_SN_MVA_LANDNETZ; no public
      charger buses.

    It prices the agents' planned injections: fixed sensitivities predict voltages and signed branch
    flows over the horizon, shadow prices on violated limits are updated once per round and sent back
    as a network price per step and agent. Agents re-plan in the same step (weak connection); the rounds
    stop when the predicted voltages and flows are within the priced limits (up to VOLTAGE_TOLERANCE_PU
    and LOADING_TOLERANCE_PCT) and the prices no longer change by more than price_tolerance, or after
    MAX_PRICE_ROUNDS. The AC power flow runs once per step, in the last round, on the final injections.

    Parameters
    ----------
    topology : str
        'vorstadtnetz' (default) or 'landnetz', see above.
    trafo_sn_mva : float, optional
        Transformer rating (MVA); None (default) = the topology's TRAFO_SN_MVA_*.
    slack_vm_pu : float
        Voltage of the MV slack (p.u.), default 1.0.
    agent_bus : dict
        {agent_id: bus name}, e.g. {'H1_1': 'loadbus_1_5'}.
    public_charger_bus : dict
        {charger bus name: feeder node}, e.g. {'pev_1': 'bus_1_14'}: a new bus per public
        charger, on a 20 m stub from the node. Its load is a background load (column of the
        same name); a charger without a column stays unloaded. Ignored for topology='landnetz'.
    background_load_file : str
        Required. CSV (title line, then time + one column per bus name, kW, one row per step) of
        the background consumers: loads that only buy from the retailer, not in the market.
    start_time : str or None
        Simulation start ('YYYY-MM-DD HH:MM:SS'): the background file is read from this row on.
        None = the file starts at the simulation start.
    voltage_price_step, loading_price_step : float
        Shadow price step size for voltage (EUR/kWh per p.u.) and loading (EUR/kWh per %).
    adaptive_price_step : bool
        False (default): fixed price steps. True: every limit at every step adapts its own step
        from the base step (STEP_GROW / STEP_SHRINK above); a limit without response for
        STALL_ROUNDS rounds keeps its price and its violation (not enough flexibility).
    price_tolerance : float
        EUR/kWh, the rounds of a step stop once no agent's price changes by more than this
        and the predicted grid is within its limits.
    price_on : bool
        True (default): the network sends prices on violated limits. False: no network price
        (both price steps 0), only the power flow. Independent of the market's LEM_enabled.
    v_lower_limit_pu, v_upper_limit_pu : float
        LV bus voltage limits (p.u.), default 0.90 and 1.10. Priced with a margin of
        VOLTAGE_MARGIN_PU inside them; the power flow reports a violation outside them.
    max_loading_pct : float
        Line and transformer loading limit (%), default 80, in both flow directions. Priced
        from LOADING_MARGIN_PCT below it; the power flow reports a violation above it.

    Inputs
    ------
    injection_plan : list of dict
        [{agent_id, start_step, injection_kw: [..]}], planned injection (kW, > 0 injection) from
        absolute step start_step on; one per connected agent. The first entry sets the agent's load
        in this step's power flow.

    States
    ------
    converged, violation : bool
        Power flow converged; any voltage or loading limit exceeded (or no convergence).
    v_min_pu, v_max_pu : float
        Lowest / highest LV bus voltage (p.u.); 0 if the power flow did not converge.
    max_line_loading_pct, trafo_loading_pct : float
        Highest line / transformer loading (%).
    bus_voltage_pu : dict
        {bus name: voltage (p.u.)} for every LV bus (busbar to end of the feeder); an agent's
        voltage is that of its bus in agent_bus.
    network_prices : dict or None
        {agent_id: [network price per absolute step]} (EUR/kWh) on net injection;
        None (not sent) once the prices of this step have converged.
    price_rounds : int
        Price updates done in this step so far.
    current_network_price : dict
        {agent_id: network price (EUR/kWh) of this step, as last sent to the agents}.
    """

    # defaults; a YAML 'parameters' block only needs the keys it changes (merged in __init__)
    parameters = {'topology': 'vorstadtnetz', 'trafo_sn_mva': None, 'slack_vm_pu': 1.0, 'agent_bus': {},
                  'public_charger_bus': {}, 'background_load_file': None, 'start_time': None,
                  'voltage_price_step': 0.5, 'loading_price_step': 1.0e-3,
                  'price_tolerance': 1e-3, 'price_on': True,
                  'adaptive_price_step': False,
                  'v_lower_limit_pu': 0.90, 'v_upper_limit_pu': 1.10, 'max_loading_pct': 80.0}
    inputs = {'injection_plan': []}
    outputs = {}
    states = {'converged': True, 'v_min_pu': 1.0, 'v_max_pu': 1.0, 'max_line_loading_pct': 0.0, 'trafo_loading_pct': 0.0,
              'bus_voltage_pu': {}, 'violation': False, 'network_prices': {},
              'price_rounds': 0, 'current_network_price': {}}
    time_step_size = 1
    time = None
    simulator_type = SimulatorType.HYBRID
    triggers = ['injection_plan']               # every new plan starts a pricing round
    non_persistent = ['network_prices']         # not sent once converged, which ends the step's loop

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Illuminator replaces the class defaults with the YAML block: merge them back in
        p = {**type(self).parameters, **self._model.parameters}
        if not p['background_load_file']:
            raise ValueError("Network: parameter 'background_load_file' is required")
        price_on = p['price_on']
        self.voltage_price_step = p['voltage_price_step'] if price_on else 0.0
        self.loading_price_step = p['loading_price_step'] if price_on else 0.0
        self.price_tolerance = p['price_tolerance']
        self.adaptive_price_step = p['adaptive_price_step']
        self.v_lower_limit_pu, self.v_upper_limit_pu = p['v_lower_limit_pu'], p['v_upper_limit_pu']
        self.max_loading_pct = p['max_loading_pct']

        topology = p['topology']
        self.net = build_net(topology, p['trafo_sn_mva'], p['slack_vm_pu'])
        bus_index = lambda name: self.net.bus.index[self.net.bus['name'] == name][0]   # bus names are unique
        # public charger buses, each on a short stub from its feeder node; added before the LV bus
        # list and the branch ratings below, so their voltages and stub flows are monitored and priced
        chargers = p['public_charger_bus'] if topology == 'vorstadtnetz' else {}
        for charger, node in chargers.items():
            bus = pp.create_bus(self.net, vn_kv=0.4, name=charger)
            pp.create_line(self.net, from_bus=bus_index(node), to_bus=bus, length_km=CHARGER_STUB_KM,
                           std_type=CHARGER_STUB_TYPE, name=f"Stub {charger}")
        # LV buses only (0.4 kV): the MV bus is excluded from the voltage summary
        is_lv = self.net.bus['vn_kv'] < 1.0
        self.lv_buses = self.net.bus.index[is_lv]
        # branch ratings (MW at nominal voltage, unity power factor): lines, then the trafo
        line_kv = self.net.bus.loc[self.net.line['from_bus'], 'vn_kv'].to_numpy()
        line_rating = np.sqrt(3) * line_kv * (self.net.line['max_i_ka'] * self.net.line['df'] * self.net.line['parallel']).to_numpy()
        self.branch_rating_mw = np.r_[line_rating, self.net.trafo['sn_mva'].to_numpy()]

        # one load element per agent and per background consumer, set every step
        self.agent_bus_idx = {a: bus_index(b) for a, b in p['agent_bus'].items()}
        self.agent_load_idx = {a: pp.create_load(self.net, bus=b, p_mw=0.0, name=f"Load {a}")
                               for a, b in self.agent_bus_idx.items()}
        background = read_profiles(p['background_load_file'], p['start_time']).drop(columns='time')
        self.background_kw = background.to_numpy(float)                       # (steps, n_background)
        self.background_load_idx = [pp.create_load(self.net, bus=bus_index(b), p_mw=0.0, name=f"Background {b}")
                                    for b in background.columns]

        self.agents = list(self.agent_load_idx)
        self.voltage_sensitivity, self.flow_sensitivity = self._sensitivities()
        # baseline per absolute step, filled for the 24 h window ahead as the simulation gets there
        n_steps = len(self.background_kw)
        self.base_voltage = np.full((n_steps, len(self.voltage_sensitivity)), np.nan)
        self.base_flow = np.full((n_steps, len(self.flow_sensitivity)), np.nan)
        # shadow prices and the prices last sent to the agents, per absolute step
        self.shadow_price_vmax = np.zeros_like(self.base_voltage)
        self.shadow_price_vmin = np.zeros_like(self.base_voltage)
        self.shadow_price_flow_fwd = np.zeros_like(self.base_flow)    # flow above +max_loading
        self.shadow_price_flow_rev = np.zeros_like(self.base_flow)    # flow below -max_loading
        self.sent_prices = np.zeros((n_steps, len(self.agents)))
        self.price_rounds = 0
        # adaptive price step: each limit's own step and its violation in the last round (nan = none yet)
        self.step_size = {'vmax': np.full_like(self.base_voltage, self.voltage_price_step),
                          'vmin': np.full_like(self.base_voltage, self.voltage_price_step),
                          'fwd': np.full_like(self.base_flow, self.loading_price_step),
                          'rev': np.full_like(self.base_flow, self.loading_price_step)}
        self.last_violation = {k: np.full_like(v, np.nan) for k, v in self.step_size.items()}
        self.no_response_rounds = {k: np.zeros(v.shape, int) for k, v in self.step_size.items()}

    def step(self, time: int, inputs: dict = None, max_advance: int = 900) -> int:
        data = self.unpack_inputs(inputs)
        # one entry per agent (a single connection arrives unwrapped); skip empty initial values
        unwrap = lambda x: [g for g in ([x] if isinstance(x, dict) else x) if g]
        plans = unwrap(data.get('injection_plan', []))

        # baseline of the 24 h window ahead: the first step fills it, every later step adds the newest step
        steps_per_day = round(24 * 3600 / (self._model.time_step_size * self.time_resolution))
        window = np.arange(time, min(time + steps_per_day, len(self.background_kw)))
        self._baseline(window[np.isnan(self.base_voltage[window, 0])])

        self._set_background(time)
        for g in plans:                                # the plan's first entry is this step's injection
            self.net.load.at[self.agent_load_idx[g['agent_id']], 'p_mw'] = -g['injection_kw'][0] / 1000

        # rounds within one step: a new step resets the counter
        self.price_rounds = self.price_rounds + 1 if time == self.time else 1

        # the prices use the linear prediction, not the power flow, so the AC power flow only
        # runs in the last round: the injections are final there and it is what gets monitored
        prices, voltage_violation, loading_violation = self.price(time, plans)
        change = np.abs(prices[time:] - self.sent_prices[time:]).max()
        logger.debug(f"t={time} round={self.price_rounds} max price change={change:.3e} EUR/kWh, "
                     f"voltage violation={voltage_violation:.4f} pu, loading violation={loading_violation:.2f} %"
                     + (f" (incl. unresolvable {self.unresolved_loading:.2f} %)"
                        if self.unresolved_loading > loading_violation else ""))
        # converged = the predicted grid is within its limits and the prices have settled
        converged = (not self.voltage_price_step and not self.loading_price_step) or (
            voltage_violation <= VOLTAGE_TOLERANCE_PU and loading_violation <= LOADING_TOLERANCE_PCT
            and change <= self.price_tolerance)

        if not converged and self.price_rounds <= MAX_PRICE_ROUNDS:
            self.sent_prices = prices
            results = {'network_prices': {a: prices[:, k].tolist() for k, a in enumerate(self.agents)}}
        else:
            results = self.power_flow()
            results['network_prices'] = None      # converged: agents keep their last plan
        results['price_rounds'] = self.price_rounds
        results['current_network_price'] = dict(zip(self.agents, self.sent_prices[time].tolist()))

        self.set_states(results)
        self.time = time
        return time + self._model.time_step_size

    def _read_results(self):
        """LV bus voltages (p.u.) and signed line + trafo active power flows (% of rating) of the last
        power flow; > 0 from the line's from_bus and from the trafo's HV side (import), < 0 reverse."""
        voltage = self.net.res_bus.loc[self.lv_buses, 'vm_pu'].to_numpy()
        flow = np.r_[self.net.res_line['p_from_mw'].to_numpy(),
                     self.net.res_trafo['p_hv_mw'].to_numpy()] / self.branch_rating_mw * 100
        return voltage, flow

    def _set_background(self, t):
        self.net.load.loc[self.background_load_idx, 'p_mw'] = self.background_kw[t] / 1000

    def _baseline(self, steps):
        """Fill base_voltage (n_bus) and base_flow (n_branch) of every step in `steps`: power flow
        with that step's background loads and zero agent injection."""
        self.net.load.loc[list(self.agent_load_idx.values()), 'p_mw'] = 0.0   # the step sets them again
        for t in steps:
            self._set_background(t)
            pp.runpp(self.net)
            self.base_voltage[t], self.base_flow[t] = self._read_results()

    def _sensitivities(self, delta_kw=1.0):
        """
        Finite-difference sensitivities around zero agent injection and the mean background load.

        Returns voltage sensitivity (n_bus, n_agents) in p.u./kW and signed flow sensitivity
        (n_branch, n_agents) in %/kW, for +1 kW injection per agent.
        """
        self.net.load.loc[self.background_load_idx, 'p_mw'] = self.background_kw.mean(axis=0) / 1000
        pp.runpp(self.net)
        voltage_ref, flow_ref = self._read_results()
        voltage_sensitivity = np.zeros((len(voltage_ref), len(self.agents)))
        flow_sensitivity = np.zeros((len(flow_ref), len(self.agents)))
        for k, agent_id in enumerate(self.agents):
            row = self.agent_load_idx[agent_id]
            self.net.load.at[row, 'p_mw'] = -delta_kw / 1000     # +delta_kw injection
            pp.runpp(self.net)
            voltage, flow = self._read_results()
            self.net.load.at[row, 'p_mw'] = 0.0
            voltage_sensitivity[:, k] = (voltage - voltage_ref) / delta_kw
            flow_sensitivity[:, k] = (flow - flow_ref) / delta_kw
        return voltage_sensitivity, flow_sensitivity

    def price(self, time, plans):
        """
        One shadow price update on the planned injections; returns prices (n_steps, n_agents) in EUR/kWh
        and the largest predicted voltage (p.u.) and loading (%) violation of the priced limits over the
        planned steps (0 when all are within).

        Each plan fills planned_injection[start_step:start_step+H, agent] (kW). Voltages and signed flows are
        predicted linearly, every limit's shadow price moves by its price step times its
        violation (kept >= 0), and
        price[t, agent] = sum over limits of shadow_price[t] * d(limit)/d(injection of agent).
        Only the planned steps from `time` on (the agents' 24 h window) are updated; other steps keep their
        prices. Limits frozen by the adaptive price step (_price_step) keep their price and are left out of
        the returned violations; self.unresolved_loading keeps the loading violation including them (log).
        """
        planned_injection = np.zeros_like(self.sent_prices)
        for g in plans:
            start, end = g['start_step'], g['start_step'] + len(g['injection_kw'])
            planned_injection[start:end, self.agents.index(g['agent_id'])] = g['injection_kw']

        ahead = slice(time, max((g['start_step'] + len(g['injection_kw']) for g in plans), default=time))   # planned steps ahead
        predicted_voltage = self.base_voltage[ahead] + planned_injection[ahead] @ self.voltage_sensitivity.T
        predicted_flow = self.base_flow[ahead] + planned_injection[ahead] @ self.flow_sensitivity.T
        # signed distance beyond each priced limit (> 0 = violated)
        over_vmax = predicted_voltage - (self.v_upper_limit_pu - VOLTAGE_MARGIN_PU)
        under_vmin = (self.v_lower_limit_pu + VOLTAGE_MARGIN_PU) - predicted_voltage
        over_fwd = predicted_flow - (self.max_loading_pct - LOADING_MARGIN_PCT)
        over_rev = -(self.max_loading_pct - LOADING_MARGIN_PCT) - predicted_flow
        resolvable = {}     # violation per limit type, 0 where the limit is frozen (not enough flexibility)
        for limit, shadow, violation in (('vmax', self.shadow_price_vmax, over_vmax), ('vmin', self.shadow_price_vmin, under_vmin),
                                         ('fwd', self.shadow_price_flow_fwd, over_fwd), ('rev', self.shadow_price_flow_rev, over_rev)):
            step, frozen = self._price_step(limit, ahead, shadow[ahead], violation)
            shadow[ahead] = np.where(frozen, shadow[ahead], np.maximum(0.0, shadow[ahead] + step * violation))
            resolvable[limit] = np.where(frozen, 0.0, violation)
        self.unresolved_loading = max(0.0, over_fwd.max(initial=0.0), over_rev.max(initial=0.0))   # incl. frozen, for the log

        voltage_violation = max(0.0, resolvable['vmax'].max(initial=0.0), resolvable['vmin'].max(initial=0.0))
        loading_violation = max(0.0, resolvable['fwd'].max(initial=0.0), resolvable['rev'].max(initial=0.0))
        prices = ((self.shadow_price_vmax - self.shadow_price_vmin) @ self.voltage_sensitivity
                  + (self.shadow_price_flow_fwd - self.shadow_price_flow_rev) @ self.flow_sensitivity)   # (n_steps, n_agents)
        return prices, voltage_violation, loading_violation

    def _price_step(self, limit, ahead, shadow, violation):
        """(price step, frozen) of one limit type ('vmax', 'vmin', 'fwd', 'rev') over the steps `ahead`: the
        fixed base step and nothing frozen, or (adaptive_price_step) each limit's own step, x STEP_GROW where
        the violation stays and shrinks by less than STALL_RATIO, x STEP_SHRINK where it changed sign under a
        price; frozen where it changed by less than NO_RESPONSE_RATIO for STALL_ROUNDS rounds in a row."""
        base = self.voltage_price_step if limit in ('vmax', 'vmin') else self.loading_price_step
        if not self.adaptive_price_step:
            return base, np.zeros(violation.shape, bool)
        step, last = self.step_size[limit][ahead], self.last_violation[limit][ahead]
        stalled = (violation > 0) & (last > 0) & (violation > STALL_RATIO * last)
        no_response = stalled & (np.abs(violation - last) < NO_RESPONSE_RATIO * last)
        overshoot = (violation * last < 0) & (shadow > 0)
        rounds = np.where(no_response, self.no_response_rounds[limit][ahead] + 1, 0)
        frozen = rounds >= STALL_ROUNDS
        step = np.clip(np.where(stalled & ~frozen, step * STEP_GROW, np.where(overshoot, step * STEP_SHRINK, step)),
                       STEP_MIN * base, STEP_MAX * base)
        self.step_size[limit][ahead], self.last_violation[limit][ahead] = step, violation
        self.no_response_rounds[limit][ahead] = rounds
        return step, frozen

    def power_flow(self):
        """Run the AC power flow and summarize it; a failed solve is reported, not raised."""
        try:
            pp.runpp(self.net)
        except pp.LoadflowNotConverged:
            return {'converged': False, 'v_min_pu': 0.0, 'v_max_pu': 0.0,
                    'max_line_loading_pct': 0.0, 'trafo_loading_pct': 0.0,
                    'bus_voltage_pu': {}, 'violation': True}

        voltage = self.net.res_bus.loc[self.lv_buses, 'vm_pu']
        line = float(self.net.res_line['loading_percent'].max())
        trafo = float(self.net.res_trafo['loading_percent'].max())
        v_min, v_max = float(voltage.min()), float(voltage.max())
        return {
            'converged': True,
            'v_min_pu': v_min,
            'v_max_pu': v_max,
            'max_line_loading_pct': line,
            'trafo_loading_pct': trafo,
            'bus_voltage_pu': dict(zip(self.net.bus.loc[self.lv_buses, 'name'], voltage.astype(float))),
            'violation': (v_min < self.v_lower_limit_pu or v_max > self.v_upper_limit_pu
                          or max(line, trafo) > self.max_loading_pct),
        }
