"""Clean obvious bad ticks from Yahoo FX quotes.

Yahoo's quotes for thinly traded or restricted currencies (THB, IDR, INR in
particular) contain one-day spikes: a 3-5% jump that fully reverses the next
day. No real SGD cross moves like that. In a chain-linked index the jump and
its reversal mostly cancel, but they still inflate volatility and add noise
to the basket regression.

A spike is a day whose log return exceeds ``threshold`` and is followed by a
return of the opposite sign, also above ``threshold``, that undoes most of it
(what is left is under ``reversal`` times the first move). The spiked level is
dropped and filled with the previous day's level. A genuine level shift that
does not reverse is kept. The latest observation cannot be checked (there is
no next day yet), so it is never removed.
"""

import numpy as np
import pandas as pd

SPIKE_THRESHOLD = 0.02  # 2% in one day
SPIKE_REVERSAL = 0.5    # next day undoes at least half of the move


def remove_reversal_spikes(levels, threshold=SPIKE_THRESHOLD, reversal=SPIKE_REVERSAL):
    """Return (cleaned levels, number of spikes removed per column)."""
    returns = np.log(levels / levels.shift(1))
    following = returns.shift(-1)
    spike = (
        (returns.abs() > threshold)
        & (following.abs() > threshold)
        & (np.sign(returns) != np.sign(following))
        & ((returns + following).abs() < reversal * returns.abs())
    )
    cleaned = levels.mask(spike).ffill()
    return cleaned, spike.sum().astype(int).rename("spikes_removed")
