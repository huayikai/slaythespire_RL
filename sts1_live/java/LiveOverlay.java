package stspolicylive;

import basemod.BaseMod;
import basemod.interfaces.PostRenderSubscriber;
import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.Input;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.Texture;
import com.badlogic.gdx.graphics.g2d.BitmapFont;
import com.badlogic.gdx.graphics.g2d.GlyphLayout;
import com.badlogic.gdx.graphics.g2d.SpriteBatch;
import com.badlogic.gdx.graphics.g2d.freetype.FreeTypeFontGenerator;
import com.badlogic.gdx.utils.Align;
import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;
import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.helpers.ImageMaster;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Collections;
import java.util.List;

@SpireInitializer
public final class LiveOverlay implements PostRenderSubscriber {
    private static final Color BACKGROUND = new Color(0.055f, 0.078f, 0.11f, 0.87f);
    private static final Color ACCENT = new Color(0.54f, 0.86f, 0.96f, 1.0f);
    private final Path display;
    private final GlyphLayout layout = new GlyphLayout();
    private BitmapFont font;
    private FreeTypeFontGenerator fontGenerator;
    private long nextRead;
    private List<String> lines = Collections.emptyList();

    public static void initialize() {
        String filename = System.getenv("STS_POLICY_LIVE_HUD");
        if (filename != null && !filename.isEmpty()) {
            BaseMod.subscribe(new LiveOverlay(Paths.get(filename)));
        }
    }

    private LiveOverlay(Path display) {
        this.display = display;
    }

    @Override
    public void receivePostRender(SpriteBatch batch) {
        if (Gdx.input.isKeyJustPressed(Input.Keys.F8)) {
            try {
                Files.write(display.resolveSibling("pause"), new byte[0]);
            } catch (IOException ignored) {
                // The companion may have already closed.
            }
        }
        long now = System.nanoTime();
        if (now >= nextRead) {
            nextRead = now + 150_000_000L;
            try {
                lines = Files.readAllLines(display, StandardCharsets.UTF_8);
            } catch (IOException ignored) {
                lines = Collections.emptyList();
            }
        }
        if (lines.isEmpty()) {
            return;
        }
        Color previous = new Color(batch.getColor());
        float scale = Settings.scale;
        if (font == null) {
            fontGenerator = new FreeTypeFontGenerator(Gdx.files.internal("font/zhs/NotoSansMonoCJKsc-Regular.otf"));
            FreeTypeFontGenerator.FreeTypeFontParameter params = new FreeTypeFontGenerator.FreeTypeFontParameter();
            params.size = Math.max(12, Math.round(19 * scale));
            params.incremental = true;
            params.characters = "";
            font = fontGenerator.generateFont(params);
        }
        int count = Math.min(4, lines.size());
        float left = 18 * scale;
        float bottom = 30 * scale;
        float height = (18 + 25 * count) * scale;
        Texture pixel = ImageMaster.WHITE_SQUARE_IMG;
        batch.setColor(BACKGROUND);
        batch.draw(pixel, left, bottom, 550 * scale, height);
        batch.setColor(previous);
        for (int i = 0; i < count; i++) {
            layout.setText(font, lines.get(i), 0, lines.get(i).length(), i == 0 ? ACCENT : Color.WHITE,
                    522 * scale, Align.left, false, "…");
            font.draw(batch, layout, left + 14 * scale, bottom + height - (10 + i * 25) * scale);
        }
    }

    @SpirePatch(cls = "communicationmod.GameStateConverter", method = "getCommunicationState")
    public static final class MapPosition {
        @SpirePostfixPatch
        public static String Postfix(String __result) {
            JsonObject message = new JsonParser().parse(__result).getAsJsonObject();
            if (!message.has("game_state") || AbstractDungeon.getCurrMapNode() == null) {
                return __result;
            }
            MapRoomNode node = AbstractDungeon.getCurrMapNode();
            JsonObject position = new JsonObject();
            position.addProperty("x", node.x);
            position.addProperty("y", node.y);
            message.add("sts_policy_map", position);
            return message.toString();
        }
    }
}

