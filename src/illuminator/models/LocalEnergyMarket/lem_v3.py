from illuminator.builder import ModelConstructor

EPS_KWH = 1e-9       # smaller remainders count as matched


class LEM(ModelConstructor):
    """
    Local energy market. collects the agents' bids, clears them in a single
    double-sided call auction (midpoint price per matched pair) and leaves the rest
    to the retailer (sell at FiT, buy at ToU). 

    Parameters
    ----------
    LEM_enabled : bool
        True (default) to enable the LEM; False = baseline: nothing is matched, every bid is returned
        as unmatched (settled with the retailer).

    Inputs
    ------
    bids : list of dict
        One bid per connected agent: {agent_id, bid_type ('SELL' / 'BUY' / 'NONE'), qty_kwh, asking_price}.

    States
    ------
    trades : list of dict
        [{seller, buyer, qty_kwh, price}], sent back to every agent.
    unmatched : list of dict
        The unmatched remainder of every bid ({**bid, qty_kwh: remainder}).
    """

    parameters = {'LEM_enabled': True}
    inputs = {'bids': []}
    outputs = {}
    states = {'trades': [], 'unmatched': []}
    time_step_size = 1
    time = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Illuminator replaces the class defaults with the YAML block: merge them back in
        p = {**type(self).parameters, **self._model.parameters}
        self.lem_enabled = p['LEM_enabled']

    def step(self, time: int, inputs: dict = None, max_advance: int = 900) -> int:
        bids = self.unpack_inputs(inputs).get('bids', [])

        trades, unmatched = self.clear([b for b in bids if b])
        self.set_states({'trades': trades, 'unmatched': unmatched})
        self.time = time
        return time + self._model.time_step_size

    def clear(self, bids):
        """
        One double-sided call auction. Sells ascending by asking price, buys
        descending, matched in order while ask <= bid; each matched pair clears
        at the mean of its two prices (midpoint pricing). Equal prices keep the
        order of `bids`, which makes the result deterministic. Whatever is not
        matched goes to the retailer.

        Returns
        -------
        trades : list of dict
            List of all trades that occurred.
        unmatched : list of dict
            The unmatched remainder of every bid.
        """
        sells = sorted((b for b in bids if b['bid_type'] == 'SELL'), key=lambda b: b['asking_price'])
        buys = sorted((b for b in bids if b['bid_type'] == 'BUY'), key=lambda b: b['asking_price'], reverse=True)
        sell_left = [b['qty_kwh'] for b in sells]
        buy_left = [b['qty_kwh'] for b in buys]

        trades = []
        i = j = 0
        # baseline operation (LEM disabled): no matching, every bid goes to the retailer
        while (self.lem_enabled and i < len(sells) and j < len(buys)
               and sells[i]['asking_price'] <= buys[j]['asking_price']):
            sell, buy = sells[i], buys[j]
            qty = min(sell_left[i], buy_left[j])

            trades.append({'seller': sell['agent_id'], 'buyer': buy['agent_id'], 'qty_kwh': qty,
                           'price': (sell['asking_price'] + buy['asking_price']) / 2})     # midpoint price

            sell_left[i] -= qty
            buy_left[j] -= qty
            if sell_left[i] <= EPS_KWH:
                i += 1
            if buy_left[j] <= EPS_KWH:
                j += 1

        unmatched = [{**b, 'qty_kwh': left} for b, left in zip(sells, sell_left) if left > EPS_KWH] \
                  + [{**b, 'qty_kwh': left} for b, left in zip(buys, buy_left) if left > EPS_KWH]

        return trades, unmatched
