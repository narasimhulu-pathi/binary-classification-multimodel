from config.settings import RANDOM_STATE


def sample_rows(df, n):
    """Seeded random sample of at most n rows, keeping the original index."""
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=RANDOM_STATE)
