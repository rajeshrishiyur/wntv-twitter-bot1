const { chromium } = require('playwright-extra');
const stealth = require('puppeteer-extra-plugin-stealth')();
chromium.use(stealth);

const fs = require('fs');
const path = require('path');

const TWEETS_FILE = 'tweets.json';
const userDataDir = path.join(__dirname, 'chrome-profile');

async function loginAndSaveState() {
  console.log('Opening browser with stealth mode to bypass Twitter restrictions...');
  
  const context = await chromium.launchPersistentContext(userDataDir, {
    channel: 'chrome',
    headless: false,
    viewport: null,
    ignoreDefaultArgs: ["--enable-automation"]
  });

  const page = await context.newPage();
  console.log('Navigating to Twitter...');
  await page.goto('https://twitter.com/login');
  
  console.log('👉 Please log in manually in the opened browser window.');
  console.log('💡 TIP: If you see the "temporarily limited" error again, click "Continue with Google" instead of typing your email!');
  console.log('👉 Once you are fully logged in and see your home feed, close the browser window manually.');
  
  await context.waitForEvent('close', { timeout: 0 });
  console.log('Browser closed. Your session is permanently saved!');
}

async function postNextTweet() {
  const tweets = JSON.parse(fs.readFileSync(TWEETS_FILE, 'utf8'));
  const tweetToPost = tweets.find(t => !t.posted);

  if (!tweetToPost) {
    console.log('All tweets have already been posted!');
    return;
  }

  console.log(`Posting tweet ID ${tweetToPost.id}...`);

  let context;
  try {
    context = await chromium.launchPersistentContext(userDataDir, {
      channel: 'chrome',
      headless: true,
      viewport: null,
      ignoreDefaultArgs: ["--enable-automation"]
    });
  } catch (err) {
    console.error('Error launching Chrome:', err.message);
    return;
  }

  const page = await context.newPage();

  try {
    console.log('Navigating to Twitter...');
    await page.goto('https://twitter.com/compose/tweet', { waitUntil: 'domcontentloaded', timeout: 60000 });
    
    const composeBoxSelector = '[data-testid="tweetTextarea_0"]';
    
    try {
        await page.waitForSelector(composeBoxSelector, { timeout: 15000 });
    } catch (e) {
        console.error("Could not find the tweet compose box. Make sure you ran 'node index.js login' first.");
        await context.close();
        return;
    }
    
    console.log('Typing tweet...');
    await page.fill(composeBoxSelector, tweetToPost.text);
    
    if (tweetToPost.image && fs.existsSync(tweetToPost.image)) {
      console.log('Attaching image...');
      const fileInputSelector = 'input[data-testid="fileInput"]';
      await page.setInputFiles(fileInputSelector, tweetToPost.image);
      await page.waitForTimeout(3000);
    }

    console.log('Clicking post button...');
    const postButtonSelector = '[data-testid="tweetButton"]';
    await page.waitForSelector(postButtonSelector);
    // Force click using JavaScript to bypass any hidden overlays Twitter puts on top
    await page.evaluate((selector) => {
      document.querySelector(selector).click();
    }, postButtonSelector);

    await page.waitForTimeout(5000);
    console.log('Tweet posted successfully!');

    tweetToPost.posted = true;
    fs.writeFileSync(TWEETS_FILE, JSON.stringify(tweets, null, 2));

  } catch (error) {
    console.error('Failed to post tweet:', error);
  } finally {
    await context.close();
  }
}

async function main() {
  const arg = process.argv[2];
  if (arg === 'login') {
    await loginAndSaveState();
  } else if (arg === 'post') {
    await postNextTweet();
  } else {
    console.log('Usage:');
    console.log('  node index.js login   - Log into Twitter once (saves session)');
    console.log('  node index.js post    - Post the next tweet in the queue');
  }
}

main();