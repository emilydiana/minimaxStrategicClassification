"""
Fetch the Law School Admission Council data (National Longitudinal Bar Passage Study, Wightman 1998)
and write datasets/law_school.csv.

The copy used here is the one distributed with the R package `fairml` (data set
`law.school.admissions`, 20,800 students who entered law school in 1991, pre-processed as in
Komiyama et al. 2018). It is read from the CRAN mirror on GitHub. Requires `pip install pyreadr`.

Columns written: lsat, ugpa, gender (female/male), race (asian/black/hisp/other/white),
fam_inc (family income bracket 1-5), age, cluster (law school tier), fulltime, bar (1 = passed the bar
exam on the first try).

Usage: python analysis/get_law_school.py        (run from the repository root)
"""
import os, sys, tempfile, urllib.request

URL = 'https://raw.githubusercontent.com/cran/fairml/master/data/law.school.admissions.rda'
OUT = os.path.join('datasets', 'law_school.csv')


def main():
    import pyreadr
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'law.school.admissions.rda')
        urllib.request.urlretrieve(URL, path)
        d = pyreadr.read_r(path)['law.school.admissions']
    d = d.rename(columns={'race1': 'race'})
    d['bar'] = (d['bar'].astype(str) == 'TRUE').astype(int)
    for col in ('gender', 'race', 'cluster', 'fulltime'):
        d[col] = d[col].astype(str)
    cols = ['lsat', 'ugpa', 'gender', 'race', 'fam_inc', 'age', 'cluster', 'fulltime', 'bar']
    d[cols].to_csv(OUT, index=False)
    print('wrote %s: %d rows' % (OUT, len(d)))


if __name__ == '__main__':
    sys.exit(main())
