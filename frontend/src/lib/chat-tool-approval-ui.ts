/**
 * Chat layout when a human-review interrupt is open (tool approval vs other reviews).
 */

export {
  chatHumanReviewUsesStackedDecisionLayout,
  chatToolApprovalReplacesComposer,
  composerHumanReviewPending,
  isToolApprovalInterrupt,
  shouldDismissToolApprovalOnAction,
} from './interrupt-contract.ts';