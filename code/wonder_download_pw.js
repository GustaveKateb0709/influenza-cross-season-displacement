#!/usr/bin/env node
/**
 * WONDER D176 (Provisional Mortality Statistics, 2018-Last Week) weekly form-automation download
 * Usage: node wonder_download_pw.js <MMWR year> <output csv path>
 * Route: Playwright (Chromium, headed) real-browser click on Send + Export Results -> CSV download
 * Settings: B_1=MMWR Week, B_2=Residence States and Puerto Rico, MMWR mode, year filter,
 *           Show Totals/Zero/Suppressed all checked -> suppressed values appear as Suppressed
 *           in the Notes/Deaths columns
 * Note: set PLAYWRIGHT_CORE_PATH to the playwright-core module if it is not resolvable
 *       from the working directory.
 */
const { chromium } = require(process.env.PLAYWRIGHT_CORE_PATH || 'playwright-core');
const fs = require('fs');

const YEAR = process.argv[2];
const OUT = process.argv[3];
if (!YEAR || !OUT) { console.error('usage: node wonder_download_pw.js <MMWR year> <output csv>'); process.exit(1); }

(async () => {
  const browser = await chromium.launch({ headless: false, channel: 'chromium' });
  const page = await browser.newPage();
  page.setDefaultTimeout(300000);

  await page.goto('https://wonder.cdc.gov/mcd-icd10-provisional.html', { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#wonderform');
  await page.click('input[name="action-I Agree"]');
  await page.waitForLoadState('domcontentloaded');
  await page.waitForSelector('select[name="B_1"]');
  await page.waitForFunction(() => window.formHasLoaded === true, null, { timeout: 60000 }).catch(() => {});
  await page.waitForTimeout(3000);

  const NATIONAL = process.env.NATIONAL || '0';
  const CAUSE = process.env.CAUSE || '';
  const UCD = process.env.UCD === '1';
  const log = await page.evaluate((a) => { const yv = a.year, NATIONAL = a.nat, CAUSE = a.cause, UCD = a.ucd === '1';
    const f = document.forms['wonderform'];
    const out = [];
    const set = (n, v) => {
      const el = f.elements[n];
      if (!el) { out.push('MISS:' + n); return; }
      el.value = v;
      try { el.dispatchEvent(new Event('change', { bubbles: true })); } catch (e) {}
      out.push(n + '=' + v);
    };
    const rd = document.getElementById('RO_datesMMWR'); if (rd) rd.click();
    if (NATIONAL !== '1') {
      const rl = document.getElementById('RO_locationD176.V90'); if (rl) rl.click();
      set('B_2', 'D176.V90-level1');
    }
    set('B_1', 'D176.V100-level2');
    set('B_3', '*None*'); set('B_4', '*None*'); set('B_5', '*None*');
    set('F_D176.V100', yv);
    if (CAUSE && !UCD) {
      if (CAUSE.startsWith('GR')) {
        const rm = document.getElementById('RO_mcdD176.V15'); if (rm) { rm.click(); out.push('click mcdV15'); }
        const sel = f.elements['L_D176.V15'];
        if (sel) {
          [...sel.options].forEach(o => { o.selected = (o.value === CAUSE); });
          try { sel.dispatchEvent(new Event('change', { bubbles: true })); } catch (e) {}
          out.push('L_D176.V15=' + CAUSE);
        } else out.push('MISS:L_D176.V15');
      } else {
        const ta = f.elements['V_D176.V13']; if (ta) { ta.value = CAUSE; out.push('V13=' + CAUSE); }
      }
    }
    if (CAUSE && UCD) { const ru = document.getElementById('RO_ucdD176.V2'); if (ru) ru.click(); const tu = f.elements['V_D176.V2']; if (tu) { tu.value = CAUSE; out.push('V2=' + CAUSE); } }
    const ex = f.elements['O_change_action-Send-Export Results'];
    if (ex) { ex.checked = true; ex.dispatchEvent(new Event('change', { bubbles: true })); }
    set('O_export-format', 'csv');
    for (const nm of ['O_show_totals', 'O_show_zeros', 'O_show_suppressed']) {
      const c = f.elements[nm]; if (c) c.checked = true;
    }
    set('O_precision', '0'); set('O_timeout', '180');
    return out.join(' | ');
  }, {year: YEAR, nat: process.env.NATIONAL || '0', cause: CAUSE, ucd: process.env.UCD || '0'});
  console.log('SET:', log);

  if (process.env.DEBUG_PAGE === '1') {
    await Promise.all([
      page.waitForNavigation({ timeout: 600000 }).catch(e => console.log('nav:', e.message.slice(0,100))),
      page.click('input[name="action-Send"]'),
    ]);
    await page.waitForTimeout(5000);
    console.log('TITLE:', await page.title());
    const txt = await page.evaluate(() => document.body.innerText);
    fs.writeFileSync(OUT.replace(/\.csv$/, '.page.txt'), txt);
    const i = txt.indexOf('Messages');
    console.log('MSG:', i >= 0 ? txt.slice(i, i + 500).replace(/\n/g, ' ') : 'none');
  } else {
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 600000 }),
      page.click('input[name="action-Send"]'),
    ]);
    const tmp = await download.path();
    const content = fs.readFileSync(tmp);
    fs.writeFileSync(OUT, content);
    console.log('SAVED:', OUT, 'bytes:', content.length, 'lines:', content.toString().split('\n').length);
  }
  await browser.close();
})().catch(e => { console.error('ERR:', e.message.slice(0, 400)); process.exit(1); });
