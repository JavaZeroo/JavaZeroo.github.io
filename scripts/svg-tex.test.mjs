// Run with Node >= 22.12: node --experimental-strip-types --test scripts/svg-tex.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { chromium } from 'playwright';
import { mathSvg } from '../src/components/figures/tex.ts';

test('stretchy math annotations remain complete SVG and do not swallow following diagram nodes', async () => {
  const formulas = [
    String.raw`x^{\mathsf T}(Wc)=(W^{\mathsf T}x)^{\mathsf T}c`,
    String.raw`x^{\mathsf T}\underbrace{(Wc)}_{k}=\underbrace{(W^{\mathsf T}x)^{\mathsf T}}_{\widehat q^{\mathsf T}}c`,
    String.raw`W\underbrace{\sum_j p_j c_j}_{z\in\mathbb R^{512}}`,
  ];
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    for (const formula of formulas) {
      const result = mathSvg(formula);
      const markup = `<svg xmlns="http://www.w3.org/2000/svg"><g id="formula">${result.inner}</g><rect id="next-node" x="20" y="20" width="200" height="80"/></svg>`;
      await page.setContent(markup);
      const actual = await page.evaluate(markup => {
        const xml = new DOMParser().parseFromString(markup, 'image/svg+xml');
        const rect = document.querySelector('#next-node');
        return {
          xmlError: xml.querySelector('parsererror')?.textContent ?? null,
          directChild: rect.parentElement === document.querySelector('body > svg'),
          width: rect.getBoundingClientRect().width,
        };
      }, markup);
      assert.equal(actual.xmlError, null, formula);
      assert.equal(actual.directChild, true, formula);
      assert.equal(actual.width, 200, formula);
      assert.ok(result.vb[2] > 0 && result.vb[3] > 0);
    }
  } finally { await browser.close(); }
});
