/** Throwaway spike — model-authored TSX shape (allowlisted kit only). */
import React from 'react';
import { Cite, Card, Text, Stack } from './askpdf-canvas-kit.tsx';

export default function SampleResearchCanvas(): React.ReactElement {
  return (
    <Card title="Evidence summary (spike)">
      <Stack gap={12}>
        <Text>
          Claim A is supported by{' '}
          <Cite id="src_doc_ab12_p4">Smith et al. (2024), p.4</Cite> and contrasts with{' '}
          <Cite id="src_doc_cd34_p9">Jones (2023), p.9</Cite>.
        </Text>
        <button
          type="button"
          id="throw-error"
          onClick={() => {
            throw new Error('intentional canvas crash');
          }}
        >
          Throw error
        </button>
        <button type="button" id="probe-fetch">
          Probe fetch (should fail)
        </button>
        <button type="button" id="probe-top-nav">
          Probe top navigation (should fail)
        </button>
      </Stack>
    </Card>
  );
}