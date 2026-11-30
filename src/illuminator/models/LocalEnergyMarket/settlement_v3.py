from illuminator.builder import ModelConstructor


class Settlement(ModelConstructor):
    """
    Bills every agent each step: P2P trades at their clearing price, the unmatched
    remainder at the retailer's tariff (buy at ToU, sell at FiT), and the net injection
    at the network price.

    Parameters
    ----------
    fit_price, tou_price : float
        EUR/kWh the retailer pays for export / charges for import.

    Inputs
    ------
    trades : list of dict
        Matched trades from the LEM (same step).
    unmatched : list of dict
        Unmatched remainder of every bid from the LEM (same step).
    network_price : dict
        {agent_id: EUR/kWh} network price of this step on net injection, from the Network.

    States
    ------
    cost : dict
        {agent_id: EUR} net cost this step (negative = revenue).
    dso_balance : float
        EUR the DSO collects this step from network prices minus what it pays out
        (positive prices on injection charged, negative ones paid); > 0 = surplus.
    """

    parameters = {'fit_price': 0.06, 'tou_price': 0.25}
    inputs = {'trades': [], 'unmatched': [], 'network_price': {}}
    outputs = {}
    states = {'cost': {}, 'dso_balance': 0.0}
    time_step_size = 1
    time = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Illuminator replaces the class defaults with the YAML block: merge them back in
        p = {**type(self).parameters, **self._model.parameters}
        self.fit_price, self.tou_price = p['fit_price'], p['tou_price']

    def step(self, time: int, inputs: dict = None, max_advance: int = 900) -> int:
        cost, injection_kwh = {}, {}
        data = self.unpack_inputs(inputs)
        for t in data.get('trades') or []:
            value = t['qty_kwh'] * t['price']
            cost[t['buyer']] = cost.get(t['buyer'], 0.0) + value
            cost[t['seller']] = cost.get(t['seller'], 0.0) - value
            injection_kwh[t['buyer']] = injection_kwh.get(t['buyer'], 0.0) - t['qty_kwh']
            injection_kwh[t['seller']] = injection_kwh.get(t['seller'], 0.0) + t['qty_kwh']
        for u in data.get('unmatched') or []:
            value = u['qty_kwh'] * (self.tou_price if u['bid_type'] == 'BUY' else -self.fit_price)
            cost[u['agent_id']] = cost.get(u['agent_id'], 0.0) + value
            sign = -1.0 if u['bid_type'] == 'BUY' else 1.0
            injection_kwh[u['agent_id']] = injection_kwh.get(u['agent_id'], 0.0) + sign * u['qty_kwh']
        # every bid ends up in trades or unmatched, so sold - bought is the agent's net injection
        network_price = data.get('network_price') or {}
        dso_balance = 0.0
        for a, kwh in injection_kwh.items():
            network_cost = network_price.get(a, 0.0) * kwh
            cost[a] += network_cost
            dso_balance += network_cost
        self.set_states({'cost': cost, 'dso_balance': dso_balance})
        self.time = time
        return time + self._model.time_step_size

