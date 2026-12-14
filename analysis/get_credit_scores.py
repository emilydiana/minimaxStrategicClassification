"""
Fetch the credit score tables by race and write them to datasets/credit_scores/.

Source: TransUnion TransRisk scores of 174,047 individuals (2003), tabulated by race in the Federal
Reserve Board's 2007 Report to the Congress on Credit Scoring and Its Effects on the Availability and
Affordability of Credit. The digitized tables are the ones used by Hardt, Price and Srebro (2016) and
distributed with the fairmlbook code (code/creditscore/data).

Files written:
  transrisk_cdf_by_race_ssa.csv          cumulative distribution of the score within each group (percent)
  transrisk_performance_by_race_ssa.csv  share of bad performers at each score within each group (percent)
  totals.csv                             number of individuals in each group

The score is on a 0-100 scale in steps of 0.5; it is close to the percentile rank in the whole sample.

Usage: python analysis/get_credit_scores.py        (run from the repository root)
"""
import os, sys, urllib.request

BASE = 'https://raw.githubusercontent.com/fairmlbook/fairmlbook.github.io/master/code/creditscore/data/'
FILES = ['transrisk_cdf_by_race_ssa.csv', 'transrisk_performance_by_race_ssa.csv', 'totals.csv']
OUT = os.path.join('datasets', 'credit_scores')


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in FILES:
        urllib.request.urlretrieve(BASE + name, os.path.join(OUT, name))
        print('wrote', os.path.join(OUT, name))


if __name__ == '__main__':
    sys.exit(main())
