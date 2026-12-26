// Run with Playwright and local Edge, against the running development server.
const { chromium } = require("playwright");
const fs = require("node:fs");
(async () => {
  const out = "experiments/ui-" + Date.now();
  fs.mkdirSync("experiments", { recursive: true });
  fs.mkdirSync(out);
  console.log(out);
  const browser = await chromium.launch({
    channel: "msedge",
    headless: true,
    chromiumSandbox: true,
  });
  try {
    const mobile = process.argv.includes("--mobile");
    const page = await browser.newPage({
      deviceScaleFactor: mobile ? 0.45 : 0.34,
      viewport: mobile
        ? { width: 390, height: 844 }
        : { width: 1366, height: 900 },
    });
    const failures = [];
    page.on("pageerror", (e) => failures.push(e.message));
    page.on("response", (r) => {
      if (r.status() >= 400) failures.push([r.status(), r.url()]);
    });
    await page.goto(process.argv.includes("--production") ? "http://127.0.0.1:18000" : "http://127.0.0.1:5173");
    const buttons = page.locator("nav button");
    await buttons.first().waitFor();
    if ((await buttons.count()) !== 12) throw Error("Expected 12 pages");
    const rows = [];
    for (let i = 0; i < 12; i++) {
      const b = buttons.nth(i);
      await b.click();
      if (mobile && i === 1) {
        const date = page.getByLabel("Market date");
        await date.selectOption("2025-12-17");
        await page.getByLabel("Expiry").selectOption({ label: "2025-12-30" });
        const button = page.getByRole("button", { name: /Export [1-9]/ });
        const [download] = await Promise.all([
          page.waitForEvent("download"),
          button.click(),
        ]);
        const exported = fs
          .readFileSync(await download.path(), "utf8")
          .trim()
          .split(/\r?\n/);
        if (
          exported.length < 2 ||
          !exported.slice(1).every((line) => line.includes("2025-12-30"))
        )
          failures.push("expiry export");
        console.log("Exported", exported.length - 1);
        await page.getByLabel("Expiry").selectOption("All");
        await date.selectOption("2025-12-15");
      }
      if (mobile && i === 7) {
        await page.getByLabel("Checkpoint").selectOption("Scaled 42");
        await page.getByLabel("Neural gradient").selectOption("FP64 autodiff");
      }
      if (i === 7)
        await page.getByRole("button", { name: /run comparison/i }).click();
      await page.waitForTimeout(750);
      await page.waitForLoadState("networkidle");
      await page.waitForFunction(
        () => !document.querySelector("main").innerText.includes("Computing"),
        null,
        { timeout: 120000 },
      );
      if ([5, 7].includes(i))
        await page
          .locator(".js-plotly-plot")
          .first()
          .waitFor({ timeout: 90000 });
      await page.waitForTimeout(1000);
      const row = await page.evaluate(() => ({
        page: document.querySelector("h1").innerText,
        overflow: document.documentElement.scrollWidth - innerWidth,
        charts: document.querySelectorAll(".js-plotly-plot").length,
        text: document.querySelector("main").innerText,
      }));
      if (
        row.text.includes("Computing") ||
        row.page !== (await b.textContent()).replace(/^\d{2}\s*/, "").trim() ||
        row.overflow > 0
      )
        failures.push(row.page);
      rows.push(row);
      console.log(i, row.page, row.overflow, row.charts);
      await page.screenshot({ path: out + "/" + i + ".png", fullPage: true });
    }
    fs.writeFileSync(
      out + "/check.json",
      JSON.stringify({ rows, failures }, null, 2),
    );
    console.log(failures);
    if (failures.length) process.exitCode = 1;
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
