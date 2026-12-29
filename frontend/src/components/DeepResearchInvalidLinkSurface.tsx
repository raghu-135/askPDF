import React from 'react';
import { Alert, Box, Button, Paper } from '@mui/material';
import { DEEP_RESEARCH_INVALID_LINK_MESSAGE } from '../lib/deep-research-url-restore.ts';

export default function DeepResearchInvalidLinkSurface({
  onDismiss,
  message = DEEP_RESEARCH_INVALID_LINK_MESSAGE,
}: {
  onDismiss: () => void;
  message?: string;
}) {
  return (
    <Paper
      elevation={0}
      data-testid="deep-research-invalid-link-alert"
      sx={{ height: '100%', p: 3 }}
    >
      <Alert severity="error" sx={{ mb: 2 }}>{message}</Alert>
      <Button variant="outlined" onClick={onDismiss}>Dismiss</Button>
    </Paper>
  );
}