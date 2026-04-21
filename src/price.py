import logging
import threading

logger = logging.getLogger(__name__)


def _fetch_price_with_timeout(symbol, timeout_secs=8):
    """Run yfinance in a daemon thread and return (price, prev_close) or raise."""
    import yfinance as yf

    result = {"price": None, "prev": None, "error": None}

    def _fetch():
        try:
            stock = yf.Ticker(symbol)
            info = stock.fast_info
            result["price"] = round(info.last_price, 2)
            result["prev"] = round(info.previous_close, 2)
        except (KeyError, AttributeError):
            try:
                hist = stock.history(period="2d")
                if not hist.empty and len(hist) >= 2:
                    result["price"] = round(float(hist["Close"].iloc[-1]), 2)
                    result["prev"] = round(float(hist["Close"].iloc[-2]), 2)
                else:
                    result["error"] = "No history data"
            except Exception as e:
                result["error"] = str(e)
        except Exception as e:
            result["error"] = str(e)

    t = threading.Thread(target=_fetch, daemon=True)
    t.start()
    t.join(timeout=timeout_secs)

    if t.is_alive():
        raise TimeoutError(f"yfinance timed out after {timeout_secs}s for {symbol}")
    if result["error"]:
        raise ValueError(result["error"])
    return result["price"], result["prev"]


def get_price_info(ticker, indian_tickers=None):
    """Return (current_price, day_change_pct) for a ticker, or (None, None) on failure."""
    if indian_tickers is None:
        indian_tickers = []
    try:
        symbol = ticker + ".NS" if ticker in indian_tickers else ticker
        price, prev_close = _fetch_price_with_timeout(symbol)
        if price is None or prev_close is None:
            return None, None
        change_pct = round(((price - prev_close) / prev_close) * 100, 2)
        return price, change_pct
    except Exception as e:
        logger.warning(f"Could not fetch price for {ticker}: {e}")
        return None, None
