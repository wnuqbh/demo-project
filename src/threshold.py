def threshold_predict(df):
    return (
        (df["failed_logins"] > 3) &
        (df["login_attempts"] > 5) &
        (df["ip_reputation_score"] > 0.5)
    ).astype(int)