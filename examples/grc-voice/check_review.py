"""Smoke test a generated packet with an installed Chromium. No ballot is saved."""
import argparse
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify(packet):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH"),
                                     args=["--mute-audio", "--autoplay-policy=no-user-gesture-required"])
        page = browser.new_page(viewport={"width": 390, "height": 844}, accept_downloads=False)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(packet.resolve().as_uri(), wait_until="domcontentloaded")
        assert page.evaluate("cases.length") == 15
        assert page.evaluate("cases.flatMap(x=>x.clips).length") == 37
        page.click("#next")
        assert page.evaluate("index") == 0
        page.fill("#code", "UI_test")
        page.select_option("#tradition", "koine")
        page.click("#next")
        assert page.evaluate("index") == 0
        page.evaluate("""async () => {
            const audio = document.querySelector("audio");
            audio.playbackRate = 2;
            await new Promise((resolve, reject) => {
                const delay = setTimeout(() => reject(Error("Playback stalled at " + audio.currentTime)), 20000);
                audio.addEventListener("ended", () => {clearTimeout(delay); resolve();}, {once:true});
                audio.play().catch(reject);
            });
        }""")
        assert page.evaluate("votes[0][0].heard")
        # One real playback above. Exercise all navigation and completion
        # states with simulated ended events and intercept the save action.
        page.evaluate("""() => {
            let exported = false;
            HTMLAnchorElement.prototype.click = function() {
                exported = this.download === 'greek-review-UI_test.json';
            };
            for (let i=0; i<15; i++) {
                if (i !== index || document.documentElement.scrollWidth > window.innerWidth)
                    throw Error('Index mismatch or overflow on case ' + i);
                if (i && !get('tradition').disabled) throw Error('Convention unlocked');
                for (const a of document.querySelectorAll('audio')) a.dispatchEvent(new Event('ended'));
                for (const s of document.querySelectorAll('main select')) {
                    s.selectedIndex = 1;
                    s.dispatchEvent(new Event('change'));
                }
                get('next').click();
            }
            if (!exported) throw Error('Missing export');
        }""")
        assert not errors, errors
        browser.close()
        print("Mobile layout, playback, incomplete ratings, simulated navigation and export passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    verify(parser.parse_args().packet)
