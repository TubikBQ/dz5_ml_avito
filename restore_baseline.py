"""Restore only the supplied BERT4Rec checkpoint from the original starter ZIP."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

EXPECTED = '242c26347f2866bf28e5fe7374e6c5068e48f68963e3a44cb1e0c26135301e29'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--starter', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('checkpoints/bert4rec.pt'))
    args = parser.parse_args()
    with ZipFile(args.starter) as archive:
        matches = [name for name in archive.namelist() if name.endswith('/checkpoints/bert4rec.pt')
                   or name == 'checkpoints/bert4rec.pt']
        if len(matches) != 1:
            parser.error('starter must contain exactly one checkpoints/bert4rec.pt')
        data = archive.read(matches[0])
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        parser.error('BERT4Rec checkpoint SHA-256 mismatch')
    if args.output.exists() and args.output.read_bytes() != data:
        parser.error('refusing to overwrite a different existing checkpoint')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print('BERT4Rec restored; SHA-256 verified')


if __name__ == '__main__':
    main()
