from illuminator.builder import ModelConstructor
from illuminator.builder.model import SimulatorType
import json
import os

import numpy as np
import cvxpy as cp
import pandas as pd

EPSILON_KWH = 1e-3       # smaller remainders count as matched
DAY_WEIGHT = 0.5         # weight of today's observation when it updates the time-of-day profile
STEP_WEIGHT = 0.3        # EWMA weight within the day, used for slots without a profile yet
CURTAILMENT_COST = 1e-4  # EUR/kWh, tie-breaker: curtail PV only when it pays
CYCLING_COST = 1e-4      # EUR/kWh on charge + discharge: no simultaneous charge/discharge to burn energy
SHEDDING_COST = 10.0     # EUR/kWh, value of lost load: shedding is a last-resort feasibility slack, far above ToU


class Agent(ModelConstructor):
    """
    Household agent (load, PV, optional battery, EV and flexible EV charging).

    Each step it plans its position over the next 24 h (receding horizon), sends the plan to the
    network and re-plans in the same step whenever the network answers with new prices
    (weak connection). The last plan of the step is what it bids and carries out.

    Parameters
    ----------
    agent_id : str
        Household ID: its column in the CSV files and its ID in the market.
    fit_price, tou_price : float
        EUR/kWh, the retailer's feed-in tariff (sell) and time-of-use tariff (buy).
    connection_limit : float
        kW, grid connection limit on total import and total export.
    quadratic_cost : float
        EUR/kW^2h, quadratic cost on net injection; > 0 makes the response to the
        network price gradual instead of all-or-nothing.
    LEM_enabled : bool
        False = baseline: the agent plans against the retailer only (sells at FiT,
        buys at ToU) and learns nothing. Set it together with the LEM's and the network's.
    battery : dict, optional
        max_p, min_p (kW, min_p negative), max_energy (kWh), charge_efficiency,
        discharge_efficiency, soc_min, soc_max (%).
    load_file, pv_file : str
        Required. CSVs (title line, then time + one column per agent, kW) of household load and PV:
        the agent's 24 h forecasts (perfect foresight).
    history_file : str or None, optional
        JSON of the learned time-of-day market profile (see MarketForecast): read at the start,
        written at the end of every day and of the run. None (default) = nothing is read or
        written: the agent starts without a profile and learns within the run only.
    start_time : str or None
        Simulation start ('YYYY-MM-DD HH:MM:SS'): the profile files are read from this row on.
        None = the files start at the simulation start.
    ev_file : str, optional
        CSV (title line, then time + one column per agent, kW) of home EV charging; added to
        the load. Without it the agent has no EV.
    flexible_load : dict, optional
        flexible_fraction, max_postponed_load (kWh), charger_kw (kW). Applies to the EV charging
        only, the household load is fixed. EV charging can be shifted both ways (later or earlier)
        within the day; max_postponed_load bounds the backlog in either direction.

    Inputs
    ------
    trades_from_lem, unmatched_from_lem : list
        Market result of the previous step (time-shifted).
    battery_soc : float
        Battery state of charge (%) after the previous step (time-shifted).
    network_prices : dict
        {agent_id: [network price per absolute step]} (EUR/kWh) on net injection
        (weak connection: arrives in the same step and triggers a re-plan).

    States
    ------
    bid : dict
        {agent_id, bid_type, qty_kwh, asking_price}, sent to the market.
    injection_plan : dict
        {agent_id, start_step, injection_kw: [..]}, planned net injection (kW, > 0 injection / < 0 withdrawal)
        over the next 24 h, sent to the network; its first entry is this step's injection.
    battery_setpoint : float
        Battery power this step (kW), + charge / − discharge.
    curtailment_kw : float
        PV curtailed in this step (kW).
    shed_kw : float
        Load shed (not served, not shifted) in this step (kW); 0 unless the LP has no other way out.
    ev_shift_kw : float
        EV charging shifted in this step (kW): > 0 moved earlier into this step, < 0 postponed.
    ev_backlog_kwh : float
        EV charging backlog after this step (kWh): > 0 still owed, < 0 charged early.
    """

    # defaults; a YAML 'parameters' block only needs the keys it changes (merged in __init__)
    parameters = {'agent_id': '', 'fit_price': 0.06, 'tou_price': 0.25,
                  'connection_limit': 17.25, 'quadratic_cost': 0.0,
                  'LEM_enabled': True,
                  'load_file': None, 'pv_file': None, 'ev_file': None,     # load_file, pv_file required
                  'history_file': None, 'start_time': None,
                  'battery': None, 'flexible_load': None}
    inputs = {'trades_from_lem': [], 'unmatched_from_lem': [], 'battery_soc': 0,
              'network_prices': {}}
    outputs = {}
    states = {'bid': {}, 'injection_plan': {}, 'battery_setpoint': 0, 'curtailment_kw': 0, 'shed_kw': 0,
              'ev_shift_kw': 0, 'ev_backlog_kwh': 0}
    time_step_size = 1
    time = None
    simulator_type = SimulatorType.HYBRID
    triggers = ['network_prices']                  # new prices make the agent re-plan within the step

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Illuminator replaces the class defaults with the YAML block: merge them back in
        p = {**type(self).parameters, **self._model.parameters}
        for key in ('load_file', 'pv_file'):
            if not p[key]:
                raise ValueError(f"Agent '{p['agent_id']}': parameter '{key}' is required")
        self.agent_id = p['agent_id']
        self.fit_price, self.tou_price = p['fit_price'], p['tou_price']
        self.expected_price = (self.fit_price + self.tou_price) / 2   # LEM price expected before any trade is observed
        self.connection_limit = p['connection_limit']
        self.quadratic_cost = p['quadratic_cost']
        self.lem_enabled = p['LEM_enabled']

        # 24 h forecasts (perfect foresight): this agent's column from the same CSVs the CSV models read,
        # kW per step; without an EV file the agent has no EV
        start_time = p['start_time']
        profile = lambda path: read_profiles(path, start_time)[self.agent_id].to_numpy(float)
        self.load_kw, self.pv_kw = profile(p['load_file']), profile(p['pv_file'])
        ev_file = p['ev_file']
        self.ev_kw = profile(ev_file) if ev_file else np.zeros(len(self.load_kw))

        self.network_price = np.zeros(len(self.load_kw))   # 0 until the network's first prices arrive
        self.lp_time = None              # step of the current LP (self.time is already 0 before the first step)
        self.lp = None                   # 24 h HouseholdLP, built at the first step

        # expected LEM outcome, learned from the trades / unmatched lists (none in the baseline);
        # created at the first step, when the number of steps per day is known
        self.market_forecast = None
        self.history_file = p['history_file']

        # battery (optional): limits in the units of the LP
        battery = p['battery']
        self.capacity_kwh = battery['max_energy'] if battery else 0.0
        self.soc_pct = battery['soc_min'] if battery else 0.0          # last SoC received (%)
        self.battery_lp = battery and {
            'max_charge_kw': battery['max_p'], 'max_discharge_kw': -battery['min_p'],
            'min_energy_kwh': battery['soc_min'] / 100 * battery['max_energy'],
            'max_energy_kwh': battery['soc_max'] / 100 * battery['max_energy'],
            'charge_eff': battery['charge_efficiency'] / 100, 'discharge_eff': battery['discharge_efficiency'] / 100}

        # flexible load (optional); the backlog stays 0 without it
        self.flex = p['flexible_load']
        self.cum_postponed_load = 0.0         # backlog at the start of this step, kWh
        self.cum_postponed_load_next = 0.0    # backlog after this step, committed when the next step starts

    def step(self, time: int, inputs: dict = None, max_advance: int = 900) -> int:
        data = self.unpack_inputs(inputs)
        step_hours = self._model.time_step_size * self.time_resolution / 3600.0   # 900 s → 0.25 h
        steps_per_day = round(24 / step_hours)
        horizon = slice(time, min(time + steps_per_day, len(self.load_kw)))     # receding 24 h horizon (shorter at the end of the data)

        # network price per absolute step: only sent when it changed, otherwise keep the last one
        received_prices = (data.get('network_prices') or {}).get(self.agent_id)
        if received_prices is not None:
            self.network_price = np.asarray(received_prices, float)

        # first round of a new step: commit last step's backlog, learn from last step's market
        # result, and build the LP of this step (the price rounds only re-solve it)
        if time != self.lp_time:
            self.lp_time = time
            self.cum_postponed_load = self.cum_postponed_load_next
            self.soc_pct = data.get('battery_soc', self.soc_pct)
            if self.lem_enabled and not self.market_forecast:
                self.market_forecast = MarketForecast(self.agent_id, steps_per_day, self.expected_price, self.history_file)
            if self.market_forecast and time > 0:
                self.market_forecast.observe((time - 1) % steps_per_day, data.get('trades_from_lem') or [],
                                             data.get('unmatched_from_lem') or [])
            if self.lp is None:                      # one 24 h LP, compiled once for the whole run
                self.lp = HouseholdLP(steps_per_day, self.tou_price, self.fit_price, step_hours=step_hours,
                                      battery=self.battery_lp, flex=self.flex, connection_limit=self.connection_limit,
                                      quadratic_cost=self.quadratic_cost)
            self.lp.set_step(self.load_kw[horizon], self.ev_kw[horizon], self.pv_kw[horizon],
                             **self._market_expectation(horizon, step_hours),
                             initial_battery_kwh=self.soc_pct / 100 * self.capacity_kwh,
                             initial_postponed_kwh=self.cum_postponed_load)
        plan = self.lp.solve(self.network_price[horizon])

        # apply the first step of the plan; a later re-plan in this step overwrites it
        # backlog: > 0 postponed (still owed), < 0 consumed early; round-off is clipped in set_step
        self.cum_postponed_load_next = (self.cum_postponed_load
                                        + step_hours * (plan['postpone'][0] - plan['catch_up'][0]))
        injection_now = plan['net_injection'][0]

        # bid: side and quantity from the planned position now
        bid_type = ('SELL' if injection_now * step_hours > EPSILON_KWH else
                    'BUY' if injection_now * step_hours < -EPSILON_KWH else 'NONE')

        # price: break-even quote = marginal value + network price now, where the marginal
        # value is the value of a kWh now without the LEM (re-solve with the first step's P2P
        # closed; with it open the dual would just return the expected LEM price).
        # Seller gets p - network price, buyer saves the network price, so both trade at the
        # quote; the retailer bounds it to [fit, tou].
        asking_price = 0.0
        if bid_type != 'NONE':
            marginal_value = self.lp.solve(self.network_price[horizon], p2p_closed_now=True)['marginal_value']
            asking_price = float(np.clip(marginal_value + self.network_price[time], self.fit_price, self.tou_price))

        self.set_states({
            'bid': {'agent_id': self.agent_id, 'bid_type': bid_type,
                    'qty_kwh': abs(injection_now) * step_hours, 'asking_price': asking_price},
            'injection_plan': {'agent_id': self.agent_id, 'start_step': time,
                               'injection_kw': plan['net_injection'].tolist()},
            'battery_setpoint': plan['charge'][0] - plan['discharge'][0],       # + charge / − discharge
            'curtailment_kw': plan['curtailment'][0],
            # reported only: solver noise (|x| < 1e-6) shown as 0; the plan itself is unchanged
            'shed_kw': clean(plan['shed'][0]),
            'ev_shift_kw': clean(plan['catch_up'][0] - plan['postpone'][0]),   # + = charging moved earlier into this step, − = postponed
            'ev_backlog_kwh': clean(self.cum_postponed_load_next),             # + = still owed, − = charged early
        })
        self.time = time
        return time + self._model.time_step_size

    def finalize(self):
        """Called by mosaik at the end of the run: save the learning of the last (possibly partial) day."""
        if self.market_forecast:
            self.market_forecast.save()

    def _market_expectation(self, horizon, step_hours):
        """Expected LEM price, fill shares and volume caps (kW) over the horizon."""
        if not self.lem_enabled:         # no market: every kWh settles with the retailer
            return dict(expected_price=self.expected_price, sell_fill_share=0.0, buy_fill_share=0.0,
                        lem_sell_cap=np.inf, lem_buy_cap=np.inf)
        sell_share, buy_share, expected_price, sell_cap_kwh, buy_cap_kwh = self.market_forecast.predict(horizon)
        return dict(expected_price=expected_price, sell_fill_share=sell_share, buy_fill_share=buy_share,
                    lem_sell_cap=sell_cap_kwh / step_hours, lem_buy_cap=buy_cap_kwh / step_hours)


# Helper Functions--------------------------------------------------------------------------------------------------------

def clean(x, tol=1e-6):
    """x as a float, with solver noise (|x| < tol) set to 0."""
    return 0.0 if abs(x) < tol else float(x)


def read_profiles(path, start_time=None):
    """
    Read a profile CSV from the row of `start_time` on, so that row 0 is simulation step 0.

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


class MarketForecast:
    """
    Expected LEM outcome per step, learned from the market's trades and unmatched lists.

    Every bid ends up in one of the two lists, so the agent can rebuild, per step:
    supply, demand = rest-of-market sell / buy volume (own bid removed, kWh),
    match_rate = matched volume / min(total supply, total demand) (what the aggregates miss:
    quote mismatch), and the volume-weighted clearing price. Each is kept as a time-of-day
    profile (96 slots per day, EWMA over days, saved to `path`; path None = kept in memory only,
    nothing read or saved) and, for slots without a profile, as an EWMA over the most recent steps.

    Forecast per step: fill shares sell = match_rate * min(1, demand / supply),
    buy = match_rate * min(1, supply / demand), and the LEM volume the agent can expect to
    trade at all: sell cap = match_rate * demand, buy cap = match_rate * supply (kWh).
    """
    KEYS = ('supply', 'demand', 'match_rate', 'price')

    def __init__(self, agent_id, n_slots, default_price, path):
        self.agent_id, self.default_price, self.path = agent_id, default_price, path
        self.profile = {k: np.full(n_slots, np.nan) for k in self.KEYS}
        if path and os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)
            for k in self.KEYS:
                self.profile[k] = np.array([np.nan if v is None else v for v in saved[k]], float)
        self.recent = dict.fromkeys(self.KEYS)          # within-day EWMA, None until observed

    def observe(self, slot, trades, unmatched):
        me = self.agent_id
        matched_total = sum(t['qty_kwh'] for t in trades)
        supply_total = matched_total + sum(u['qty_kwh'] for u in unmatched if u['bid_type'] == 'SELL')
        demand_total = matched_total + sum(u['qty_kwh'] for u in unmatched if u['bid_type'] == 'BUY')
        own_sell = (sum(t['qty_kwh'] for t in trades if t['seller'] == me)
                    + sum(u['qty_kwh'] for u in unmatched if u['bid_type'] == 'SELL' and u['agent_id'] == me))
        own_buy = (sum(t['qty_kwh'] for t in trades if t['buyer'] == me)
                   + sum(u['qty_kwh'] for u in unmatched if u['bid_type'] == 'BUY' and u['agent_id'] == me))
        smaller_side = min(supply_total, demand_total)
        observations = {'supply': supply_total - own_sell, 'demand': demand_total - own_buy,
                        # match rate and price are only defined when both sides bid / something traded
                        'match_rate': matched_total / smaller_side if smaller_side > EPSILON_KWH else None,
                        'price': (sum(t['qty_kwh'] * t['price'] for t in trades) / matched_total
                                  if matched_total > EPSILON_KWH else None)}
        for k, v in observations.items():
            if v is None:
                continue
            old = self.profile[k][slot]
            self.profile[k][slot] = v if np.isnan(old) else (1 - DAY_WEIGHT) * old + DAY_WEIGHT * v
            r = self.recent[k]
            self.recent[k] = v if r is None else (1 - STEP_WEIGHT) * r + STEP_WEIGHT * v
        if slot == len(self.profile['price']) - 1:       # end of the day: save (the last day is saved in finalize)
            self.save()

    def save(self):
        """Write the time-of-day profiles to `path` (read back at the start of the next run); no-op without a path."""
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        with open(self.path, 'w') as f:
            json.dump({k: [None if np.isnan(v) else float(v) for v in p] for k, p in self.profile.items()}, f)

    def predict(self, horizon):
        """sell_fill_share, buy_fill_share, expected_price, sell_cap, buy_cap (kWh) arrays for the
        absolute steps in `horizon`; fill share 0.5 and no cap where nothing is known yet."""
        slots = np.arange(horizon.start, horizon.stop) % len(self.profile['price'])     # time-of-day slots

        def series(k, default):
            x = self.profile[k][slots]
            fill = self.recent[k] if self.recent[k] is not None else default
            x[np.isnan(x)] = fill
            return x
        supply, demand = series('supply', np.nan), series('demand', np.nan)
        match_rate, expected_price = series('match_rate', 1.0), series('price', self.default_price)
        unknown = np.isnan(supply) | np.isnan(demand)

        def fill_share(other_side, own_side):
            ratio = np.divide(other_side, own_side, out=(other_side > EPSILON_KWH).astype(float),
                              where=own_side > EPSILON_KWH)
            return np.where(unknown, 0.5, match_rate * np.minimum(1.0, ratio))
        sell_cap = np.where(unknown, np.inf, match_rate * demand)
        buy_cap = np.where(unknown, np.inf, match_rate * supply)
        return fill_share(demand, supply), fill_share(supply, demand), expected_price, sell_cap, buy_cap


class HouseholdLP:
    """
    Receding-horizon household LP; index 0 is always the current step, all series have length
    n_steps (24 h).

    Built once and re-used every step: set_step() sets the forecasts, market expectation and
    initial state of the window that starts now (a window shorter than n_steps, at the end of
    the data, is masked off at its end: load, PV and limits 0, so every variable there is 0);
    solve() re-solves it in every price round. Everything that changes is a cvxpy Parameter, so
    the problem is compiled once.

    Only the volume the market is expected to absorb (lem_sell_cap / lem_buy_cap) gets the expected
    LEM price, the rest the retail tariff. Every agent also has a shedding slack: load that is not
    served at all, at SHEDDING_COST per kWh, outside the neutrality balance and the network price.
    It keeps the LP feasible and is 0 unless nothing else works.

    Parameters
    ----------
    n_steps : int
        Steps in the horizon (one day).
    tou_price, fit_price : float (EUR/kWh)
        Retail buy / sell price.
    step_hours : float (h)
    battery : dict or None
        {max_charge_kw, max_discharge_kw, min_energy_kwh, max_energy_kwh, charge_eff, discharge_eff}.
    flex : dict or None
        {flexible_fraction, max_postponed_load, charger_kw}: per step, up to
        flexible_fraction of the EV charging can be shifted down (postpone) and charging can be shifted
        up (catch_up) as long as it stays at most charger_kw. Shifts go both ways: the backlog stays in
        [-max_postponed_load, max_postponed_load] (< 0 = consumed early) and is 0 at the end of the
        horizon (energy neutrality within the window).
    connection_limit : float (kW)
        Limit on total import and total export.
    quadratic_cost : float (EUR/kW^2h)
        Quadratic cost on net injection (0 = LP).
    """

    def __init__(self, n_steps, tou_price, fit_price, *, step_hours, battery, flex, connection_limit,
                 quadratic_cost):
        self.n_steps, self.step_hours = n_steps, step_hours
        self.fit_price, self.tou_price = fit_price, tou_price
        self.battery, self.flex = battery, flex
        self.solver = cp.CLARABEL if quadratic_cost > 0 else cp.HIGHS
        self.length = n_steps            # steps of the current window (< n_steps only at the end of the data)

        # set every step (set_step); 0 after the end of the window
        self.load, self.pv = cp.Parameter(n_steps, nonneg=True), cp.Parameter(n_steps, nonneg=True)
        self.ev = cp.Parameter(n_steps, nonneg=True)              # home EV charging, the flexible part of the load
        self.active = cp.Parameter(n_steps, nonneg=True)          # 1 within the window
        self.lem_sell_cap, self.lem_buy_cap = cp.Parameter(n_steps, nonneg=True), cp.Parameter(n_steps, nonneg=True)
        self.initial_battery_kwh, self.initial_postponed_kwh = cp.Parameter(), cp.Parameter()   # backlog can be < 0
        # set every solve (price rounds)
        self.network_price = cp.Parameter(n_steps)
        self.expected_sell_price = cp.Parameter(n_steps)
        self.expected_buy_price = cp.Parameter(n_steps)

        (imported_power, exported_power, charge, discharge, catch_up, postpone, curtailment, lem_sold, lem_bought,
         shed) = (cp.Variable(n_steps, nonneg=True) for _ in range(10))
        battery_energy, postponed_energy = cp.Variable(n_steps + 1), cp.Variable(n_steps + 1)
        net_injection = exported_power - imported_power     # + = export
        consumption = self.load + self.ev - postpone + catch_up   # demand after shifting, before shedding

        self.power_balance = (self.pv - curtailment + discharge - charge - (consumption - shed) == net_injection)
        constraints = [self.power_balance, curtailment <= self.pv,
                       shed <= consumption,          # shedding slack: lost, not shifted (outside the backlog)
                       # connection limit: also keeps the LP bounded if LEM prices allow arbitrage
                       imported_power <= connection_limit * self.active, exported_power <= connection_limit * self.active,
                       # only the volume the market can absorb gets the LEM price, the rest the retail tariff
                       lem_sold <= exported_power, lem_sold <= self.lem_sell_cap,
                       lem_bought <= imported_power, lem_bought <= self.lem_buy_cap]
        cost = 0
        if battery:
            # after the end of the window charge = discharge = 0, so battery_energy stays constant there
            constraints += [charge <= battery['max_charge_kw'] * self.active,
                            discharge <= battery['max_discharge_kw'] * self.active,
                            battery_energy[0] == self.initial_battery_kwh,
                            battery_energy[1:] == battery_energy[:-1] + step_hours * (
                                battery['charge_eff'] * charge - discharge / battery['discharge_eff']),
                            battery_energy >= battery['min_energy_kwh'], battery_energy <= battery['max_energy_kwh']]
            cost += step_hours * CYCLING_COST * cp.sum(charge + discharge)
        else:
            constraints += [charge == 0, discharge == 0, battery_energy == 0]
        if flex:
            constraints += [postpone <= flex['flexible_fraction'] * self.ev,
                            self.ev - postpone + catch_up <= flex['charger_kw'] * self.active,
                            postponed_energy[0] == self.initial_postponed_kwh,
                            postponed_energy[1:] == postponed_energy[:-1] + step_hours * (postpone - catch_up),
                            # both ways: < 0 = charged early, caught up by postponing later
                            cp.abs(postponed_energy) <= flex['max_postponed_load'],
                            postponed_energy[n_steps] == 0]
        else:
            constraints += [catch_up == 0, postpone == 0, postponed_energy == 0]

        trade_cost = (cp.multiply(self.expected_buy_price, lem_bought) + tou_price * (imported_power - lem_bought)
                      - cp.multiply(self.expected_sell_price, lem_sold) - fit_price * (exported_power - lem_sold))
        cost += step_hours * cp.sum(trade_cost + CURTAILMENT_COST * curtailment + SHEDDING_COST * shed
                                    # network price on the injection without shedding: the grid never pays for lost load
                                    + cp.multiply(self.network_price, net_injection - shed))
        if quadratic_cost:      # on the net injection without shedding, like the network price
            cost += step_hours * quadratic_cost * cp.sum_squares(net_injection - shed)

        self.problem = cp.Problem(cp.Minimize(cost), constraints)
        self.results = dict(net_injection=net_injection, charge=charge, discharge=discharge,
                            catch_up=catch_up, postpone=postpone, curtailment=curtailment, shed=shed)

    def set_step(self, load, ev, pv, expected_price, *, sell_fill_share, buy_fill_share, lem_sell_cap,
                 lem_buy_cap, initial_battery_kwh, initial_postponed_kwh):
        """
        Set the window that starts now. Series cover the window (length <= n_steps, from the
        current step on); expected_price, fill shares and caps can also be scalars.

        Parameters
        ----------
        load, ev, pv : array (kW)
            Forecast household load, home EV charging and PV over the horizon.
        expected_price : float or array (EUR/kWh)
            Expected LEM clearing price.
        sell_fill_share, buy_fill_share : float or array
            Expected share of a sell / buy offer that clears on the LEM (the rest goes to the retailer).
        lem_sell_cap, lem_buy_cap : float or array (kW)
            Expected LEM volume per step; export / import above it gets FiT / ToU. inf = no cap.
        initial_battery_kwh, initial_postponed_kwh : float (kWh)
            Battery energy and flex backlog now.
        """
        self.length = n = len(load)
        pad = lambda x: np.r_[np.broadcast_to(x, n), np.zeros(self.n_steps - n)]
        self.load.value, self.ev.value, self.pv.value = pad(load), pad(ev), pad(pv)
        self.active.value = pad(1.0)
        self.lem_sell_cap.value = pad(np.nan_to_num(lem_sell_cap, posinf=1e6))
        self.lem_buy_cap.value = pad(np.nan_to_num(lem_buy_cap, posinf=1e6))
        # expected LEM prices, computed here with numpy (a product of two Parameters would not be DPP)
        self.lem_sell_price = pad(sell_fill_share * expected_price + (1 - sell_fill_share) * self.fit_price)
        self.lem_buy_price = pad(buy_fill_share * expected_price + (1 - buy_fill_share) * self.tou_price)
        battery, flex = self.battery, self.flex
        # clip: the battery model's SoC can be a hair outside the LP's limits
        self.initial_battery_kwh.value = (np.clip(initial_battery_kwh, battery['min_energy_kwh'], battery['max_energy_kwh'])
                                          if battery else 0.0)
        # clip: solver round-off can leave a hair more backlog (either sign) than the horizon can undo
        if flex:
            can_catch_up = self.step_hours * np.sum(np.maximum(flex['charger_kw'] - ev, 0.0))
            can_postpone = self.step_hours * np.sum(flex['flexible_fraction'] * ev)
            self.initial_postponed_kwh.value = float(np.clip(initial_postponed_kwh,
                                                             -min(can_postpone, flex['max_postponed_load']),
                                                             min(can_catch_up, flex['max_postponed_load'])))
        else:
            self.initial_postponed_kwh.value = 0.0

    def solve(self, network_price, p2p_closed_now=False):
        """
        Solve with the given network price (EUR/kWh, over the window). p2p_closed_now
        values the current step at the retail tariffs only (used to read the agent's own value
        of energy now).

        Returns a dict of arrays over the window: net_injection, charge, discharge, catch_up,
        postpone, curtailment, shed; plus 'marginal_value' (EUR/kWh), the value of one more kWh
        now (dual of its power balance).
        """
        n = self.length
        sell_price, buy_price = self.lem_sell_price.copy(), self.lem_buy_price.copy()
        if p2p_closed_now:
            sell_price[0], buy_price[0] = self.fit_price, self.tou_price
        self.network_price.value = np.r_[network_price, np.zeros(self.n_steps - n)]
        self.expected_sell_price.value, self.expected_buy_price.value = sell_price, buy_price

        self.problem.solve(solver=self.solver)
        if self.problem.status not in ('optimal', 'optimal_inaccurate'):
            raise RuntimeError(f"HouseholdLP: status {self.problem.status}")

        out = {name: np.array(v.value).ravel()[:n] for name, v in self.results.items()}
        # cvxpy's balance dual is minus the value of one more kW, in step-weighted EUR: -dual / step_hours gives EUR/kWh
        out['marginal_value'] = -float(self.power_balance.dual_value[0]) / self.step_hours
        return out
