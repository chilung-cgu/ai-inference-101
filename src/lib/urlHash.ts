import { INSTRUMENTS, type InstrumentId } from '../data/curriculum';

const VALID_IDS = new Set<string>(INSTRUMENTS.map((i) => i.id));

export function readInstrumentFromHash(
  hash: string,
  defaultId: InstrumentId = 'basics-warmup',
): InstrumentId {
  const cleaned = hash.replace(/^#/, '');
  if (!cleaned) return defaultId;
  const params = new URLSearchParams(cleaned);
  const raw = params.get('instrument') ?? '';
  if (VALID_IDS.has(raw)) {
    return raw as InstrumentId;
  }
  return defaultId;
}

export function formatInstrumentHash(id: InstrumentId): string {
  return `#instrument=${encodeURIComponent(id)}`;
}
