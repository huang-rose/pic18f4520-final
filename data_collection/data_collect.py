"""Collect actual LCD samples from PIC18F4520 over UART; Python 3 + pyserial."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from collections import Counter

DIVISORS_V1 = (8, 16, 0)
MARGIN_NUM32_V2_SETS = ((2, 3, 4), (4, 3, 2))


def parse_frame(lines, schema_version=1):
    """Validate a complete frame (schema v1 or v2); do not save incomplete/corrupt samples."""
    if len(lines) != 11:
        raise ValueError('wrong number of frame lines')
    if schema_version not in (1, 2):
        raise ValueError(f'unsupported schema version: {schema_version}')
    def fields(index, name, n):
        parts = lines[index].split()
        if len(parts) != n + 1 or parts[0] != name:
            raise ValueError(f'invalid {name} line')
        return parts[1:]
    bitmap = bytes.fromhex(fields(0, 'BITMAP', 1)[0])
    if len(bitmap) != 512 or not any(bitmap):
        raise ValueError('invalid/empty bitmap')
    modes = []
    seen_params = []
    for i in range(3):
        param, digit, gap = map(int, fields(1 + 3*i, 'MODE', 3))
        img = list(bytes.fromhex(fields(2 + 3*i, 'IMAGE', 1)[0]))
        scores = list(map(int, fields(3 + 3*i, 'SCORES', 10)))
        if not 0 <= digit <= 9 or len(img) != 64 or max(img) > 16:
            raise ValueError('invalid mode/image')
        best = max(range(10), key=lambda j: scores[j])
        second = max(scores[j] for j in range(10) if j != digit)
        if digit != best or gap != scores[digit] - second:
            raise ValueError('inconsistent scores/gap')
        seen_params.append(param)
        key = 'divisor' if schema_version == 1 else 'margin_num32'
        modes.append({key: param, 'image': img, 'scores': scores, 'gap': gap, 'prediction': digit})
    if schema_version == 1 and tuple(seen_params) != DIVISORS_V1:
        raise ValueError('invalid mode divisors')
    if schema_version == 2 and tuple(seen_params) not in MARGIN_NUM32_V2_SETS:
        raise ValueError('invalid mode margin_num32')
    selected, prediction = map(int, fields(10, 'RESULT', 2))
    best_mode = max(range(3), key=lambda j: modes[j]['gap'])
    if selected != best_mode:
        raise ValueError('inconsistent selected mode')
    if schema_version == 1:
        expected_pred = modes[best_mode]['prediction']
    else:
        fused = [0] * 10
        for m in modes:
            w = min(255, max(1, m['gap'] >> 6))
            for c in range(10):
                fused[c] += m['scores'][c] * w
        expected_pred = max(range(10), key=lambda c: fused[c])
    if prediction != expected_pred:
        raise ValueError('inconsistent final prediction')
    return dict(schema_version=schema_version, bitmap_hex=bitmap.hex(), modes=modes,
                selected_mode=selected, prediction=prediction)


def read_frame(port):
    lines = None
    schema_version = 1
    pending = bytearray()
    while True:
        chunk = port.read_until(b'\n', size=2048)
        if not chunk:
            continue
        pending.extend(chunk)
        if len(pending) > 4096:
            pending.clear()
            lines = None
            continue
        if not pending.endswith(b'\n'):
            continue
        line = pending.decode('ascii', errors='replace').strip()
        pending.clear()
        if line in ('DATASET_BEGIN 1', 'DATASET_BEGIN 2'):
            schema_version = int(line.split()[1])
            lines = []
        elif line == 'DATASET_END':
            if lines is not None:
                return parse_frame(lines, schema_version=schema_version)
        elif lines is not None:
            lines.append(line)
            if len(lines) > 11:
                lines = None
        elif 'Canvas Empty' in line:
            print('Canvas empty. Write the target digit first.', flush=True)


def show_bitmap(hex_data):
    raw = bytes.fromhex(hex_data)
    # PIC rotates the 8x8 image by 180 degrees before inference.
    # Show the raw bitmap in the same orientation for visual label checking.
    for y in range(63, -1, -2):
        print(''.join('##' if any(raw[yy*8 + xx//8] & (1 << (xx%8))
                                  for yy in (y, y-1) for xx in (x,x-1)) else '  '
                      for x in range(63,-1,-2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', required=True, help='e.g. COM5')
    ap.add_argument('--writer', required=True, help='anonymous writer ID, e.g. W01')
    ap.add_argument('--count', type=int, default=10, help='target samples per digit for this writer')
    ap.add_argument('--output', type=Path, default=Path('handwritten_data.jsonl'))
    args = ap.parse_args()
    if args.count <= 0: ap.error('--count must be positive')
    import serial
    counts = Counter()
    if args.output.exists():
        with args.output.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    if record['writer_id'] == args.writer:
                        counts[record['label']] += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    session = uuid4().hex
    with serial.Serial(args.port, 9600, timeout=0.25) as port, args.output.open('a', encoding='utf-8') as f:
        port.reset_input_buffer()
        for digit in range(10):
            while counts[digit] < args.count:
                print(f'\nWRITE {digit} | {counts[digit]}/{args.count} saved | clear LCD, write, press RED', flush=True)
                try:
                    record = read_frame(port)
                except ValueError as e:
                    print(f'Invalid packet: {e}. Please retry.', flush=True)
                    continue
                show_bitmap(record['bitmap_hex'])
                print(f"Label: {digit} | PIC prediction: {record['prediction']}")
                answer = input('Enter=save, r=discard/retry, q=quit: ').strip().lower()
                if answer == 'q': return
                if answer != '':
                    print('Discarded. Clear LCD and write again.')
                    port.reset_input_buffer()
                    continue
                record.update(label=digit, writer_id=args.writer, session_id=session,
                              sample_id=uuid4().hex, timestamp=datetime.now(timezone.utc).isoformat())
                f.write(json.dumps(record, separators=(',', ':')) + '\n')
                f.flush()
                counts[digit] += 1
                print(f'Saved {sum(counts.values())} samples for {args.writer}.', flush=True)
                port.reset_input_buffer()
    print(f'Done: {args.output}')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped. Previously saved samples are retained.')
