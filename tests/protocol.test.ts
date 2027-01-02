import { describe, expect, it } from 'vitest';
import { CHAT_MODEL } from '../src/models';
import { loadMessage } from '../src/protocol';

describe('loadMessage', () => {
  const load = { loadId: 3, modelId: CHAT_MODEL.id };

  it('has no subject for the plain model, as before subjects existed', () => {
    expect(loadMessage({ ...load, subject: 'none' }, { forceWasm: false })).toStrictEqual({
      type: 'load',
      loadId: 3,
      modelId: CHAT_MODEL.id,
      forceWasm: false,
    });
  });

  it('carries the subject next to the backend request', () => {
    expect(loadMessage({ ...load, subject: 'civics' }, { forceWasm: true, fallbackReason: 'why' })).toStrictEqual({
      type: 'load',
      loadId: 3,
      modelId: CHAT_MODEL.id,
      subject: 'civics',
      forceWasm: true,
      fallbackReason: 'why',
    });
  });
});
