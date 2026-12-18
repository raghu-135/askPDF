import { visit } from 'unist-util-visit';

/** Map remark-math nodes to kit MathBlock JSX (avoids hast raw nodes in SSR). */
export function remarkMathToMathBlock() {
  return (tree) => {
    visit(tree, (node) => {
      if (node.type === 'inlineMath') {
        node.type = 'mdxJsxTextElement';
        node.name = 'MathBlock';
        node.attributes = [];
        node.children = [{ type: 'text', value: node.value }];
        delete node.value;
      }
      if (node.type === 'math') {
        node.type = 'mdxJsxFlowElement';
        node.name = 'MathBlock';
        node.attributes = [{ type: 'mdxJsxAttribute', name: 'display', value: null }];
        node.children = [{ type: 'text', value: node.value }];
        delete node.value;
      }
    });
  };
}