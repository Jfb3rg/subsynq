"""Cloud reconcile for SubSynq."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import cloud_lease


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path, help='SubSynq SQLite file (requires local administrative access)')
    parser.add_argument('--provider', choices=['vast', 'runpod', 'legacy'])
    parser.add_argument('--attempt')
    parser.add_argument('--account')
    parser.add_argument('--case', help='Provider case reference, no names, keys or free text')
    parser.add_argument(
        '--confirmed-no-billing',
        action='store_true',
        help='Provider confirmed in writing that all resources for this attempt have ended or never existed',
    )
    options = parser.parse_args(args)
    if not options.database.is_file():
        parser.error('Database not found')
    fields = (options.provider, options.attempt, options.account, options.case)
    if options.confirmed_no_billing or any(fields):
        if not (options.confirmed_no_billing and all(fields)):
            parser.error('All fields and a definitive provider confirmation are required.')
        cloud_lease.record_evidence(
            options.database, options.provider, options.attempt, options.case, options.account
        )
    with cloud_lease.write(options.database) as db:
        for row in db.execute(
            """SELECT o.provider, o.label AS attempt, o.key_version AS account,
                            o.phase, o.sent, i.remote_id AS resource, o.error
                            FROM cloud_orders o LEFT JOIN cloud_instances i ON i.label=o.label
                            WHERE o.phase NOT IN ('closed','rejected','unsent') ORDER BY o.sent"""
        ):
            print(json.dumps(dict(row)))


if __name__ == '__main__':
    main()
