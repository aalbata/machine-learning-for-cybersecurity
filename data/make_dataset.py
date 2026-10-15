"""Generate the synthetic datasets used throughout the course.

Usage, from the repository root:

    python data/make_dataset.py

Writes data/flows.csv and data/urls.csv. Both files are synthetic: no record
describes a real network, host, person or website. The generator is
deterministic (fixed seed), so running it again reproduces the shipped files
byte for byte.

flows.csv: 14 days of connection records from two office sites. Benign traffic
includes behavior that resembles attacks (an IT vulnerability scanner, nightly
backups, administrators who mistype passwords), so the classes overlap the way
they do in practice. One attack family (command-and-control beaconing) first
appears on day 10, which makes time-ordered evaluation harder than random
splits. Some records are logged twice, as happens when collectors retransmit.
The column `ticket_opened` is filled in after an analyst has investigated, so
it is not available when a detector has to decide; it exists to demonstrate
target leakage.

urls.csv: benign and phishing URLs built from templates.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20251015
DATA = Path(__file__).resolve().parent

SERVICES = ["http", "https", "dns", "ssh", "ftp", "smtp", "rdp", "other"]
SERVICE_PROTOCOL = {"http": "tcp", "https": "tcp", "dns": "udp", "ssh": "tcp", "ftp": "tcp",
                    "smtp": "tcp", "rdp": "tcp", "other": "tcp"}


def _clip(x, lo, hi=None):
    return np.clip(x, lo, hi if hi is not None else np.inf)


def _lognormal(rng, mean_log, sd_log, n):
    return rng.lognormal(mean_log, sd_log, n)


def _block(rng, n, kind, days, hours, hosts, site):
    """Return a DataFrame of n records of one behavior."""
    d = {}
    d["day"] = rng.choice(days, n)
    d["hour"] = rng.choice(hours, n) if hours is not None else rng.integers(0, 24, n)
    d["site"] = site if isinstance(site, np.ndarray) else np.full(n, site)
    d["src_host"] = rng.choice(hosts, n)

    if kind == "web":
        svc = rng.choice(["http", "https"], n, p=[0.25, 0.75])
        dur = _lognormal(rng, 0.3, 1.0, n)
        sb = _lognormal(rng, 6.2, 0.9, n)
        db = _lognormal(rng, 9.0, 1.4, n)
        cnt = rng.poisson(6, n) + 1
        srv = cnt - rng.binomial(cnt, 0.2)
        serr = rng.beta(1, 30, n)
        rerr = rng.beta(1, 25, n)
        fl = np.zeros(n)
        dhc = rng.integers(5, 255, n)
    elif kind == "dns":
        svc = np.full(n, "dns")
        dur = _lognormal(rng, -3.0, 0.6, n)
        sb = _lognormal(rng, 4.0, 0.3, n)
        db = _lognormal(rng, 5.0, 0.5, n)
        cnt = rng.poisson(10, n) + 1
        srv = cnt - rng.binomial(cnt, 0.05)
        serr = np.zeros(n)
        rerr = rng.beta(1, 15, n)
        fl = np.zeros(n)
        dhc = rng.integers(1, 6, n)
    elif kind == "mail":
        svc = np.full(n, "smtp")
        dur = _lognormal(rng, 0.8, 0.8, n)
        sb = _lognormal(rng, 8.5, 1.2, n)
        db = _lognormal(rng, 5.5, 0.6, n)
        cnt = rng.poisson(3, n) + 1
        srv = cnt
        serr = rng.beta(1, 40, n)
        rerr = rng.beta(1, 40, n)
        fl = np.zeros(n)
        dhc = rng.integers(1, 20, n)
    elif kind == "admin":
        # Administrators using ssh and rdp; some mistype passwords.
        svc = rng.choice(["ssh", "rdp"], n, p=[0.7, 0.3])
        dur = _lognormal(rng, 4.5, 1.2, n)
        sb = _lognormal(rng, 7.5, 1.3, n)
        db = _lognormal(rng, 8.5, 1.3, n)
        cnt = rng.poisson(2, n) + 1
        srv = cnt
        serr = rng.beta(1, 30, n)
        rerr = rng.beta(1, 20, n)
        fl = rng.choice([0, 1, 2, 3, 4], n, p=[0.80, 0.12, 0.05, 0.02, 0.01])
        dhc = rng.integers(1, 15, n)
    elif kind == "backup":
        # Nightly backups: large uploads at night, like exfiltration.
        svc = rng.choice(["ftp", "https", "other"], n, p=[0.3, 0.5, 0.2])
        dur = _lognormal(rng, 6.0, 0.7, n)
        sb = _lognormal(rng, 16.0, 1.0, n)
        db = _lognormal(rng, 7.0, 0.8, n)
        cnt = rng.poisson(1, n) + 1
        srv = cnt
        serr = rng.beta(1, 50, n)
        rerr = rng.beta(1, 50, n)
        fl = np.zeros(n)
        dhc = rng.integers(1, 4, n)
    elif kind == "itscan":
        # The IT team's authorized vulnerability scanner: looks like a port scan.
        svc = rng.choice(SERVICES, n)
        dur = _lognormal(rng, -2.0, 1.0, n)
        sb = _lognormal(rng, 3.5, 0.8, n)
        db = _lognormal(rng, 3.0, 1.2, n)
        cnt = rng.poisson(40, n) + 1
        srv = rng.binomial(cnt, 0.3)
        serr = rng.beta(3, 4, n)
        rerr = rng.beta(4, 3, n)
        fl = np.zeros(n)
        dhc = rng.integers(100, 255, n)
    elif kind == "misconfig":
        # A misconfigured service retrying a closed port: many rejected connections.
        svc = rng.choice(["other", "http", "smtp"], n, p=[0.6, 0.2, 0.2])
        dur = _lognormal(rng, -2.5, 0.8, n)
        sb = _lognormal(rng, 4.0, 0.5, n)
        db = np.zeros(n)
        cnt = rng.poisson(25, n) + 1
        srv = cnt
        serr = rng.beta(2, 8, n)
        rerr = rng.beta(8, 2, n)
        fl = np.zeros(n)
        dhc = rng.integers(1, 3, n)
    elif kind == "scan":
        svc = rng.choice(SERVICES, n)
        dur = _lognormal(rng, -2.3, 1.0, n)
        sb = _lognormal(rng, 3.3, 0.9, n)
        db = _lognormal(rng, 2.5, 1.3, n)
        cnt = rng.poisson(55, n) + 1
        srv = rng.binomial(cnt, 0.15)
        serr = rng.beta(4, 3, n)
        rerr = rng.beta(4, 3, n)
        fl = np.zeros(n)
        dhc = rng.integers(60, 255, n)
    elif kind == "bruteforce":
        svc = rng.choice(["ssh", "ftp", "rdp"], n, p=[0.6, 0.2, 0.2])
        dur = _lognormal(rng, 1.5, 1.0, n)
        sb = _lognormal(rng, 6.5, 0.8, n)
        db = _lognormal(rng, 6.8, 0.8, n)
        cnt = rng.poisson(15, n) + 1
        srv = cnt
        serr = rng.beta(1, 15, n)
        rerr = rng.beta(2, 8, n)
        fl = rng.choice([0, 1, 2, 3, 4, 5, 6], n, p=[0.10, 0.12, 0.18, 0.2, 0.18, 0.12, 0.10])
        dhc = rng.integers(1, 10, n)
    elif kind == "dos":
        svc = rng.choice(["http", "https", "other"], n, p=[0.5, 0.3, 0.2])
        dur = _lognormal(rng, -3.0, 0.8, n)
        sb = _lognormal(rng, 3.0, 0.6, n)
        db = np.zeros(n)
        cnt = rng.poisson(120, n) + 1
        srv = cnt - rng.binomial(cnt, 0.05)
        serr = rng.beta(6, 2, n)
        rerr = rng.beta(1, 10, n)
        fl = np.zeros(n)
        dhc = rng.integers(1, 5, n)
    elif kind == "exfil":
        svc = rng.choice(["https", "dns", "other"], n, p=[0.6, 0.15, 0.25])
        dur = _lognormal(rng, 5.0, 1.0, n)
        sb = _lognormal(rng, 14.5, 1.3, n)
        db = _lognormal(rng, 6.5, 1.0, n)
        cnt = rng.poisson(2, n) + 1
        srv = cnt
        serr = rng.beta(1, 40, n)
        rerr = rng.beta(1, 30, n)
        fl = np.zeros(n)
        dhc = rng.integers(1, 6, n)
    elif kind == "c2beacon":
        # Periodic, small, regular check-ins to one external host over https.
        svc = rng.choice(["https", "http"], n, p=[0.85, 0.15])
        dur = _lognormal(rng, 0.0, 0.3, n)
        sb = _lognormal(rng, 6.0, 0.25, n)
        db = _lognormal(rng, 6.6, 0.3, n)
        cnt = rng.poisson(5, n) + 1
        srv = cnt
        serr = rng.beta(1, 40, n)
        rerr = rng.beta(1, 40, n)
        fl = np.zeros(n)
        dhc = np.ones(n, dtype=int)
    else:
        raise ValueError(kind)

    d["service"] = svc
    d["protocol"] = np.array([SERVICE_PROTOCOL[s] for s in svc])
    d["duration"] = np.round(dur, 3)
    d["src_bytes"] = np.round(sb).astype(int)
    d["dst_bytes"] = np.round(db).astype(int)
    pk = _clip(np.round((sb + db) / rng.uniform(400, 1400, n)) + rng.integers(1, 6, n), 1)
    d["packets"] = pk.astype(int)
    d["failed_logins"] = fl.astype(int)
    d["count"] = cnt.astype(int)
    d["srv_count"] = _clip(srv, 0).astype(int)
    d["serror_rate"] = np.round(serr, 3)
    d["rerror_rate"] = np.round(rerr, 3)
    d["same_srv_rate"] = np.round(_clip(srv / np.maximum(cnt, 1), 0, 1), 3)
    d["dst_host_count"] = dhc.astype(int)
    d["attack_type"] = np.full(n, kind if kind in ("scan", "bruteforce", "dos", "exfil", "c2beacon") else "normal")
    return pd.DataFrame(d)


def make_flows(rng):
    days = np.arange(14)
    hosts_a = np.array([f"A{i:03d}" for i in range(1, 141)])
    hosts_b = np.array([f"B{i:03d}" for i in range(1, 61)])
    work = np.arange(7, 20)
    night = np.array([0, 1, 2, 3, 4, 23])

    parts = []
    # Benign traffic. Site B (a branch office) is smaller and runs more remote administration.
    for site, hosts, scale, admin_share in (("A", hosts_a, 1.0, 0.04), ("B", hosts_b, 0.45, 0.09)):
        n = int(26000 * scale)
        parts.append(_block(rng, int(n * 0.55), "web", days, work, hosts, site))
        parts.append(_block(rng, int(n * 0.20), "dns", days, None, hosts, site))
        parts.append(_block(rng, int(n * 0.12), "mail", days, work, hosts, site))
        parts.append(_block(rng, int(n * admin_share), "admin", days, work, hosts, site))
        parts.append(_block(rng, int(n * 0.012), "backup", days, night, hosts[:6], site))
        parts.append(_block(rng, int(n * 0.006), "misconfig", days, None, hosts[6:9], site))
    # The authorized scanner lives at site A and runs on two days.
    parts.append(_block(rng, 160, "itscan", np.array([3, 9]), np.array([10, 11, 14]), hosts_a[9:10], "A"))

    # Attacks. Hosts at site B are compromised more often (weaker patching), so base rates differ by site.
    # A share of each attack family is stealthy: its numeric features are blended toward the benign
    # behavior it imitates, so some attacks are hard to separate from ordinary traffic.
    cover = {"scan": "web", "bruteforce": "admin", "dos": "misconfig", "exfil": "backup", "c2beacon": "web"}
    blend_cols = ["duration", "src_bytes", "dst_bytes", "packets", "failed_logins", "count", "srv_count",
                  "serror_rate", "rerror_rate", "same_srv_rate", "dst_host_count"]
    log_cols = {"duration", "src_bytes", "dst_bytes", "packets", "count", "srv_count", "dst_host_count"}

    def attack(kind, n, attack_days, hours, share_b, stealth=0.45):
        site = np.where(rng.random(n) < share_b, "B", "A")
        out = _block(rng, n, kind, attack_days, hours, hosts_a, site)
        mask_b = out["site"].to_numpy() == "B"
        out.loc[mask_b, "src_host"] = rng.choice(hosts_b, mask_b.sum())
        if hours is None:
            # Most attackers act during working hours, when their traffic blends in.
            in_work = rng.random(n) < 0.7
            out.loc[in_work, "hour"] = rng.choice(work, in_work.sum())
        idx = np.flatnonzero(rng.random(n) < stealth)
        if len(idx):
            benign = _block(rng, len(idx), cover[kind], attack_days, hours, hosts_a, "A")
            alpha = rng.uniform(0.15, 0.7, len(idx))
            for c in blend_cols:
                a = out.loc[idx, c].to_numpy(dtype=float)
                b = benign[c].to_numpy(dtype=float)
                if c in log_cols:
                    v = np.expm1(np.log1p(b) + alpha * (np.log1p(a) - np.log1p(b)))
                else:
                    v = b + alpha * (a - b)
                if out[c].dtype.kind in "iu":
                    out.loc[idx, c] = np.round(v).astype(int)
                else:
                    out.loc[idx, c] = np.round(v, 3)
            # Restore the relations that hold between columns of every other record.
            cnt = out.loc[idx, "count"].clip(lower=1).to_numpy()
            srv = np.minimum(out.loc[idx, "srv_count"].to_numpy(), cnt)
            out.loc[idx, "count"] = cnt
            out.loc[idx, "srv_count"] = srv
            out.loc[idx, "same_srv_rate"] = np.round(np.clip(srv / cnt, 0, 1), 3)
            total = out.loc[idx, "src_bytes"].to_numpy() + out.loc[idx, "dst_bytes"].to_numpy()
            pk = np.clip(np.round(total / rng.uniform(400, 1400, len(idx))) + rng.integers(1, 6, len(idx)), 1, None)
            out.loc[idx, "packets"] = pk.astype(int)
        return out

    parts.append(attack("scan", 330, days, None, 0.5))
    parts.append(attack("bruteforce", 260, days, None, 0.6))
    parts.append(attack("dos", 160, np.array([2, 6, 11]), None, 0.4))
    parts.append(attack("exfil", 110, days, np.concatenate([night, work]), 0.5))
    parts.append(attack("c2beacon", 180, np.arange(10, 14), None, 0.5))

    df = pd.concat(parts, ignore_index=True)
    minute = rng.integers(0, 60, len(df))
    second = rng.integers(0, 60, len(df))
    ts = (pd.Timestamp("2025-03-03T00:00:00Z")
          + pd.to_timedelta(df["day"], unit="D") + pd.to_timedelta(df["hour"], unit="h")
          + pd.to_timedelta(minute, unit="m") + pd.to_timedelta(second, unit="s"))
    df.insert(0, "timestamp", ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    df["label"] = (df["attack_type"] != "normal").astype(int)

    # Analysts open a ticket for most true attacks they see and for some benign alerts.
    p_ticket = np.where(df["label"] == 1, 0.85, 0.01)
    df["ticket_opened"] = (rng.random(len(df)) < p_ticket).astype(int)

    # Collector retransmissions: about 3% of records appear twice.
    dup = df.sample(frac=0.03, random_state=int(rng.integers(1 << 30)))
    df = pd.concat([df, dup], ignore_index=True)

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    cols = ["timestamp", "day", "hour", "site", "src_host", "protocol", "service", "duration",
            "src_bytes", "dst_bytes", "packets", "failed_logins", "count", "srv_count",
            "serror_rate", "rerror_rate", "same_srv_rate", "dst_host_count", "ticket_opened",
            "attack_type", "label"]
    return df[cols]


BRANDS = ["paypal", "microsoft", "apple", "amazon", "netflix", "dhl", "chase", "outlook", "office365", "linkedin"]
WORDS = ["news", "shop", "blog", "learn", "travel", "photo", "garden", "music", "health", "recipes",
         "sports", "weather", "books", "maps", "science", "school", "city", "market", "events", "jobs"]
TLDS_BENIGN = ["com", "org", "net", "edu", "ae", "co.uk", "io"]
TLDS_PHISH = ["com", "net", "xyz", "top", "info", "online", "live", "ru"]
PATHS = ["index.html", "about", "contact", "products", "article", "search?q=", "login", "account", "help"]


def make_urls(rng, n=6000, phish_share=0.10):
    rows = []
    for _ in range(n):
        phish = rng.random() < phish_share
        if not phish:
            dom = f"{rng.choice(WORDS)}{rng.choice(['', '-', ''])}{rng.choice(WORDS)}.{rng.choice(TLDS_BENIGN)}"
            sub = rng.choice(["www.", "", "m.", "blog."], p=[0.6, 0.25, 0.1, 0.05])
            path = rng.choice(PATHS)
            if path == "search?q=":
                path += str(rng.choice(WORDS))
            elif rng.random() < 0.4:
                path += f"/{rng.integers(1, 9999)}"
            scheme = "https" if rng.random() < 0.9 else "http"
            # Some legitimate sites do have login pages and brand names in the path.
            if rng.random() < 0.08:
                path = f"{rng.choice(['login', 'account', 'signin'])}"
            if rng.random() < 0.03:
                path += f"/partners/{rng.choice(BRANDS)}"
            url = f"{scheme}://{sub}{dom}/{path}"
        else:
            brand = rng.choice(BRANDS)
            style = rng.choice(["subdomain", "hyphen", "ip", "typo", "path", "shortlike"],
                               p=[0.25, 0.25, 0.1, 0.15, 0.15, 0.1])
            tld = rng.choice(TLDS_PHISH)
            if style == "subdomain":
                host = f"{brand}.com.{rng.choice(['secure', 'verify', 'account'])}-{rng.choice(WORDS)}.{tld}"
            elif style == "hyphen":
                host = f"{brand}-{rng.choice(['login', 'verify', 'support', 'update'])}.{tld}"
            elif style == "ip":
                host = ".".join(str(int(v)) for v in rng.integers(1, 255, 4))
            elif style == "typo":
                b = list(brand)
                i = int(rng.integers(0, len(b)))
                b[i] = {"a": "4", "o": "0", "l": "1", "i": "1", "e": "3"}.get(b[i], b[i] + b[i])
                host = f"{''.join(b)}.{tld}"
            elif style == "path":
                host = f"{rng.choice(WORDS)}{rng.choice(WORDS)}.{rng.choice(TLDS_BENIGN + TLDS_PHISH)}"
            else:
                host = f"{rng.choice(['bit', 'cut', 'go'])}{rng.integers(10, 99)}.{tld}"
            path = rng.choice(["login", "verify", "account/update", "secure/signin", "wp-content/" + brand,
                               "index.php", f"{brand}/login.html"])
            if rng.random() < 0.3:
                path += f"?id={rng.integers(100000, 999999)}"
            if rng.random() < 0.05:
                path = "@" + path
            scheme = "https" if rng.random() < 0.55 else "http"
            url = f"{scheme}://{host}/{path}"
        rows.append((url, int(phish)))
    return pd.DataFrame(rows, columns=["url", "label"])


def main():
    rng = np.random.default_rng(SEED)
    flows = make_flows(rng)
    flows.to_csv(DATA / "flows.csv", index=False, lineterminator="\n")
    urls = make_urls(rng)
    urls.to_csv(DATA / "urls.csv", index=False, lineterminator="\n")
    print(f"flows.csv: {len(flows)} records, {flows['label'].mean():.2%} attacks")
    print(f"urls.csv: {len(urls)} URLs, {urls['label'].mean():.2%} phishing")


if __name__ == "__main__":
    main()
