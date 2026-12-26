"""Build dataset/campaigns.npz from the public captures of the Stratosphere Laboratory (Malware Capture Facility Project).

    python collect.py --logs data/zeek --tranco data/top-1m.csv

Only the beginning of the text logs of Zeek is downloaded (about 1.6 GB, half an hour): no packet capture, no malware sample.
--tranco is the list of popular sites, https://tranco-list.eu/top-1m.csv.zip, unzipped.

Labels are inferred, nobody checked them one by one:
  benign      TCP traffic of the machines of the "CTU-Normal" captures
  background  traffic of infected machines to the vendors of their system and software (VENDORS)
  malicious   traffic of infected machines to servers whose name is not among the 100,000 most popular sites
  (left out)  traffic of infected machines to other popular sites: it may be malicious or not
  user        "CTU-Mixed" captures, real people: servers first contacted before the infection. Used for testing only.
"""
import argparse
import ipaddress
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from utils.behaviour import WINDOW, describe_pairs, first_hour

TEST_CAPTURES = Path(__file__).parent / 'dataset' / 'test_captures.txt'
SITE = 'https://mcfp.felk.cvut.cz/publicDatasets/'
MEGABYTES = {'conn.log': 5, 'ssl.log': 1, 'http.log': 1, 'dns.log': 1.5}
MEGABYTES_MIXED = {'conn.log': 12, 'ssl.log': 4, 'http.log': 8, 'dns.log': 8}
# A few logs were downloaded before these limits were lowered
LONGER = {'CTU-Malware-Capture-Botnet-3': {'conn.log': 12, 'http.log': 4, 'dns.log': 4},
          'CTU-Malware-Capture-Botnet-25-1': {'conn.log': 12, 'ssl.log': 4, 'http.log': 4, 'dns.log': 4},
          'CTU-Malware-Capture-Botnet-27-1': {'http.log': 4, 'dns.log': 4}, 'CTU-Malware-Capture-Botnet-31-1': {'dns.log': 4}}
# When each real user's machine was infected, from the README of the capture: seconds after its start, or a Unix time
INFECTED_AT = {'CTU-Mixed-Capture-1': 1437914100, 'CTU-Mixed-Capture-2': 168621, 'CTU-Mixed-Capture-3': 3000, 'CTU-Mixed-Capture-4': 1184,
               'CTU-Mixed-Capture-5': 4959, 'CTU-Mixed-Capture-9-1': 503160, 'CTU-Mixed-Capture-9-2': 10800}
MAX_PAIRS = {'benign': 600, 'malicious': 150, 'background': 150, 'user': 10**9}  # per capture, so that no capture dominates
VENDORS = re.compile(r'(^|\.)(microsoft\.com|windowsupdate\.com|windows\.com|msftncsi\.com|msn\.com|live\.com|bing\.com|msecnd\.net|akadns\.net|'
                     r'digicert\.com|verisign\.com|symcb\.com|symcd\.com|globalsign\.(com|net)|comodoca\.com|geotrust\.com|thawte\.com|entrust\.net|'
                     r'usertrust\.com|godaddy\.com|adobe\.com|macromedia\.com|mozilla\.(com|org)|skype\.com|office\.com|office\.net)$')


# First words of README lines that do not identify a malware ("Zbot at first, then others probably", "Normal + Locky")
NOT_A_NAME = {'', 'unknown', 'artemis', 'zbot', 'normal', 'access', 'of', 'the', 'a'}


# --- download -------------------------------------------------------------------------------------------------------------------------

def get(url, size=None):
    headers = {'User-Agent': 'Mozilla/5.0', **({'Range': f'bytes=0-{size - 1}'} if size else {})}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as answer:
                return answer.read(size) if size else answer.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def links(url):
    return re.findall(r'href="([^"?/][^"]*)"', get(url).decode('utf-8', 'replace'))


def download(logs):
    captures, seen = [], set()
    for name in (link.rstrip('/') for link in links(SITE) if re.match(r'CTU-(Malware|Normal|Mixed)', link)):
        variant = re.fullmatch(r'(CTU-Malware-Capture-Botnet-\d+)-\d+', name)
        if variant and variant[1] in seen:  # one capture per malware sample
            continue
        if variant:
            seen.add(variant[1])
        captures.append(name)

    def fetch(name):
        folder = 'bro/' if 'bro/' in (files := links(f'{SITE}{name}/')) else 'zeek/'
        if folder not in files:
            return
        available = links(f'{SITE}{name}/{folder}')
        limits = MEGABYTES_MIXED if 'Mixed' in name else {**MEGABYTES, **LONGER.get(name, {})}
        (logs / name).mkdir(parents=True, exist_ok=True)
        if 'README.md' in files and not (logs / name / 'README.md').exists():
            (logs / name / 'README.md').write_bytes(get(f'{SITE}{name}/README.md'))
        for log, megabytes in limits.items():
            path = logs / name / log
            if log in available and not path.exists():
                data = get(f'{SITE}{name}/{folder}{log}', int(megabytes * 2**20))
                path.write_bytes(data[:data.rfind(b'\n') + 1])
        print(name, flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, captures))


# --- read one capture -----------------------------------------------------------------------------------------------------------------

def read_log(path, columns):
    if not path.exists():
        return pd.DataFrame(columns=columns)
    with open(path, encoding='utf-8', errors='replace') as file:
        header = next((line for line in file if line.startswith('#fields')), None)
    if header is None:
        return pd.DataFrame(columns=columns)
    table = pd.read_csv(path, sep='\t', comment='#', names=header.rstrip('\n').split('\t')[1:], dtype=str, quoting=3, on_bad_lines='skip',
                        encoding='utf-8', encoding_errors='replace')
    return table.reindex(columns=columns)


def is_local(address):
    try:
        return ipaddress.ip_address(address).is_private or address.startswith('147.32.')  # 147.32.0.0/16: the university
    except ValueError:
        return None


def server_names(folder):
    names = defaultdict(set)
    for address, name in read_log(folder / 'ssl.log', ['id.resp_h', 'server_name']).dropna().drop_duplicates().itertuples(index=False):
        names[address].add(name)
    for address, name in read_log(folder / 'http.log', ['id.resp_h', 'host']).dropna().drop_duplicates().itertuples(index=False):
        names[address].add(name.split(':')[0])
    for name, answers in read_log(folder / 'dns.log', ['query', 'answers']).dropna().drop_duplicates().itertuples(index=False):
        for answer in answers.split(','):
            names[answer].add(name)
    return {address: {n.lower().strip('.') for n in found if not re.fullmatch(r'[\d.\-]*', n)} for address, found in names.items()}


def is_popular(name, popular):
    parts = name.split('.')
    return any('.'.join(parts[i:]) in popular for i in range(len(parts) - 1))


def read_capture(folder, popular):
    """Connections of the busiest local machine, and one row per server it contacted."""
    log = read_log(folder / 'conn.log', ['ts', 'id.orig_h', 'id.resp_h', 'id.resp_p', 'proto', 'duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts'])
    log.columns = ['ts', 'machine', 'server', 'server_port', 'proto', 'duration', 'up_bytes', 'down_bytes', 'up_pkts', 'down_pkts']
    numbers = log.columns.difference(['machine', 'server', 'proto'])
    log[numbers] = log[numbers].apply(pd.to_numeric, errors='coerce')
    log = log.dropna(subset=['ts', 'machine', 'server']).fillna(0)
    if log.empty:
        return None
    start, end = log.ts.min(), log.ts.quantile(0.999)
    local = {address: is_local(address) for address in {*log.machine, *log.server}}
    c = log[(log.proto == 'tcp') & (log.machine.map(local) == True) & (log.server.map(local) == False)]  # noqa: E712 (None is neither)
    if c.empty:
        return None
    c = c[c.machine == c.machine.value_counts().index[0]]
    c = c.assign(pair=folder.name + '|' + c.server)
    names = server_names(folder)
    first = c.groupby('pair').ts.min()
    servers = c.drop_duplicates('pair').set_index('pair').server
    found = [names.get(s, set()) for s in servers]
    pairs = pd.DataFrame({'capture': folder.name, 'server': servers, 'first': first.reindex(servers.index) - start,
                          'popular': [any(is_popular(n, popular) for n in names_) for names_ in found],
                          'vendor': [bool(names_) and all(VENDORS.search(n) for n in names_) for names_ in found]})
    pairs['observed'] = end - start - pairs['first']  # how long the recording went on after the first contact
    if 'Normal' in folder.name:
        pairs['kind'] = 'benign'
    elif 'Mixed' in folder.name:
        infected = INFECTED_AT.get(folder.name, 0)
        infected = infected - start if infected > 1e9 else infected
        pairs['kind'] = np.where(pairs['first'] < infected - 60, 'user', '')
    else:
        pairs['kind'] = np.where(~pairs.popular, 'malicious', np.where(pairs.vendor, 'background', ''))
    return c.drop(columns=['machine', 'server', 'proto']), pairs


# --- campaigns ------------------------------------------------------------------------------------------------------------------------

def malware_name(readme):
    match = re.search(r'(?im)^[\s\-*#]*(?:probable )?(?:malware )?name\s*:?\s*\**\s*([A-Za-z][\w.\-]+)', readme)
    name = re.sub(r'^(trojan|worm|backdoor|win32|ransom)[.:/\-]?', '', match[1].lower()) if match else ''
    return '' if name in NOT_A_NAME else {'trickster': 'trickbot', 'necurse': 'necurs'}.get(name, name)


def campaign_of(pairs, logs):
    """Captures of the same malware, or that contact the same malicious server, are one campaign: they must not be on both sides of a test."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for capture in pairs.capture.unique():
        number = re.search(r'(Botnet-\d+|Normal-\d+|Mixed-Capture-\d+)', capture)[1]
        parent[find(capture)] = find('number ' + number)
        readme = logs / capture / 'README.md'
        name = malware_name(readme.read_text(encoding='utf-8', errors='replace')) if readme.exists() else ''
        if name:
            parent[find(capture)] = find('name ' + name)
    for capture, server in pairs.loc[pairs.kind == 'malicious', ['capture', 'server']].itertuples(index=False):
        parent[find(capture)] = find('server ' + server)
    root = pairs.capture.map(find)
    return pairs.groupby(root).capture.transform('min')  # named after its first capture


def is_test(pairs, listed):
    """The test captures were drawn once, before any model was trained, and are listed in dataset/test_captures.txt.

    A campaign with captures on both sides goes to the training set, so that the test set only has unseen campaigns.
    """
    return pairs.capture.isin(listed).groupby(pairs.campaign).transform('all')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--logs', type=Path, default=Path('data/zeek'))
    parser.add_argument('--tranco', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('dataset/campaigns.npz'))
    parser.add_argument('--no-download', action='store_true', help='use what is already in --logs')
    args = parser.parse_args()
    if not args.no_download:
        download(args.logs)
    popular = {line.split(',')[1].strip() for line in args.tranco.read_text().splitlines()[:100000]}

    connections, tables = [], []
    for folder in sorted(path for path in args.logs.iterdir() if (path / 'conn.log').exists()):
        result = read_capture(folder, popular)
        if result:
            c, pairs = result
            pairs = pairs[(pairs.kind != '') & (pairs.observed >= WINDOW)]
            c = first_hour(c[c.pair.isin(pairs.index)])
            pairs = pairs[pairs.index.isin(c.pair)].sample(frac=1, random_state=0)
            pairs = pairs[pairs.groupby('kind').cumcount() < pairs.kind.map(MAX_PAIRS)]
            connections.append(c[c.pair.isin(pairs.index)])
            tables.append(pairs)
    pairs = pd.concat(tables).sort_index()
    pairs['campaign'] = campaign_of(pairs, args.logs)
    users = pairs.kind == 'user'
    pairs['split'] = np.where(users, 'users', 'train')
    listed = set(TEST_CAPTURES.read_text().split())
    pairs.loc[~users, 'split'] = np.where(is_test(pairs[~users], listed), 'test', 'train')
    features, sequences, lengths = describe_pairs(pd.concat(connections))
    pairs = pairs.loc[features.index]
    np.savez_compressed(args.out, features=features.to_numpy(np.float32), feature_names=np.array(features.columns, dtype=str),
                        sequences=sequences.astype(np.float16), lengths=lengths.astype(np.int16),
                        server=np.where(pairs.kind == 'malicious', pairs.server, '').astype(str),  # to exclude campaigns shared with other datasets
                        **{name: pairs[name].to_numpy(dtype=str) for name in ('kind', 'split', 'capture', 'campaign')})
    print(pairs.groupby(['split', 'kind']).agg(pairs=('kind', 'size'), captures=('capture', 'nunique'), campaigns=('campaign', 'nunique')))


if __name__ == '__main__':
    main()
