package com.nbursa.latentjourney;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.os.Bundle;
import android.text.InputType;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.webkit.PermissionRequest;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.util.ArrayList;
import java.util.List;

/**
 * Hosts the Latent Journey React UI in a WebView. The UI is bundled in the APK and served by
 * {@link LocalProxyServer} from http://localhost:5173, which forwards API calls to the
 * backend services running on a computer (configurable host / IP).
 */
public class MainActivity extends Activity {
    private static final String TAG = "LatentJourney";
    private static final String PREFS = "settings";
    private static final String KEY_HOST = "backend_host";
    private static final int[] FORWARD_PORTS = {8081, 8082, 8084};
    private static final int REQ_MEDIA = 42;

    private WebView webView;
    private final List<LocalProxyServer> servers = new ArrayList<>();
    private PermissionRequest pendingPermission;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        WebView.setWebContentsDebuggingEnabled(true);

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#0B0F1A"));
        webView = new WebView(this);
        root.addView(webView, new FrameLayout.LayoutParams(-1, -1));
        root.addView(buildSettingsButton());
        setContentView(root);

        configureWebView();
        startServers(getBackendHost());

        if (!getPrefs().contains(KEY_HOST)) {
            showSettingsDialog(true);
        } else {
            loadUi();
        }
    }

    private View buildSettingsButton() {
        TextView gear = new TextView(this);
        gear.setText("\u2699");
        gear.setTextColor(Color.WHITE);
        gear.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        gear.setGravity(Gravity.CENTER);
        gear.setBackgroundColor(Color.parseColor("#667C5CFF"));
        int size = (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, 40, getResources().getDisplayMetrics());
        FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(size, size, Gravity.BOTTOM | Gravity.END);
        lp.setMargins(0, 0, size / 3, size / 3);
        gear.setLayoutParams(lp);
        gear.setOnClickListener(v -> showSettingsDialog(false));
        return gear;
    }

    private void configureWebView() {
        WebSettings s = webView.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setCacheMode(WebSettings.LOAD_NO_CACHE);
        s.setLoadWithOverviewMode(true);
        s.setUseWideViewPort(true);

        webView.setWebViewClient(new WebViewClient());
        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onPermissionRequest(PermissionRequest request) {
                runOnUiThread(() -> handleWebPermission(request));
            }
        });
    }

    // ------------------------------------------------------------ camera / mic permissions

    private void handleWebPermission(PermissionRequest request) {
        List<String> needed = new ArrayList<>();
        for (String res : request.getResources()) {
            if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(res)
                    && checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                needed.add(Manifest.permission.CAMERA);
            }
            if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(res)
                    && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                needed.add(Manifest.permission.RECORD_AUDIO);
            }
        }
        if (needed.isEmpty()) {
            request.grant(request.getResources());
        } else {
            pendingPermission = request;
            requestPermissions(needed.toArray(new String[0]), REQ_MEDIA);
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode != REQ_MEDIA || pendingPermission == null) return;
        List<String> granted = new ArrayList<>();
        for (String res : pendingPermission.getResources()) {
            String perm = PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(res) ? Manifest.permission.CAMERA
                    : PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(res) ? Manifest.permission.RECORD_AUDIO : null;
            if (perm != null && checkSelfPermission(perm) == PackageManager.PERMISSION_GRANTED) granted.add(res);
        }
        if (granted.isEmpty()) pendingPermission.deny();
        else pendingPermission.grant(granted.toArray(new String[0]));
        pendingPermission = null;
    }

    // ------------------------------------------------------------ local proxy servers

    private void startServers(String host) {
        stopServers();
        int[] ports = new int[FORWARD_PORTS.length + 1];
        ports[0] = LocalProxyServer.UI_PORT;
        System.arraycopy(FORWARD_PORTS, 0, ports, 1, FORWARD_PORTS.length);
        for (int p : ports) {
            LocalProxyServer srv = new LocalProxyServer(p, getAssets()::open, host);
            try {
                srv.start();
                servers.add(srv);
            } catch (Exception e) {
                Log.e(TAG, "could not bind 127.0.0.1:" + p, e);
                if (p == LocalProxyServer.UI_PORT) {
                    Toast.makeText(this, "Port " + p + " busy: " + e.getMessage(), Toast.LENGTH_LONG).show();
                }
            }
        }
    }

    private void stopServers() {
        for (LocalProxyServer s : servers) s.stop();
        servers.clear();
    }

    private void loadUi() {
        webView.loadUrl("http://localhost:" + LocalProxyServer.UI_PORT + "/");
    }

    // ------------------------------------------------------------ settings

    private SharedPreferences getPrefs() { return getSharedPreferences(PREFS, MODE_PRIVATE); }

    private String getBackendHost() { return getPrefs().getString(KEY_HOST, "192.168.1.100"); }

    private void showSettingsDialog(boolean firstRun) {
        int pad = (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, 20, getResources().getDisplayMetrics());
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(pad, pad / 2, pad, 0);

        TextView info = new TextView(this);
        info.setText("Latent Journey's AI services (Go gateway :8080, ML :8081, id-rs :8082, "
                + "llm :8083, ego :8084, embeddings :8085, plus Ollama) run on your computer via "
                + "'make dev'. Enter that computer's IP address or hostname on the same network.\n\n"
                + "Emulator tip: use 10.0.2.2 to reach the host machine.");
        box.addView(info);

        EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setHint("e.g. 192.168.1.100");
        input.setText(getBackendHost());
        input.setSingleLine(true);
        box.addView(input);

        AlertDialog.Builder b = new AlertDialog.Builder(this)
                .setTitle("Backend host")
                .setView(box)
                .setCancelable(!firstRun)
                .setPositiveButton("Save & load", (d, w) -> {
                    String host = sanitizeHost(input.getText().toString());
                    if (host.isEmpty()) host = getBackendHost();
                    getPrefs().edit().putString(KEY_HOST, host).apply();
                    for (LocalProxyServer s : servers) s.setBackendHost(host);
                    loadUi();
                });
        if (!firstRun) {
            b.setNeutralButton("Reload", (d, w) -> webView.reload());
            b.setNegativeButton("Cancel", null);
        }
        b.show();
    }

    /** Accepts "http://1.2.3.4:5173/" style input and reduces it to a bare host. */
    static String sanitizeHost(String raw) {
        String h = raw.trim();
        h = h.replaceFirst("^[a-zA-Z]+://", "");
        int slash = h.indexOf('/');
        if (slash >= 0) h = h.substring(0, slash);
        if (!h.startsWith("[")) {
            int colon = h.lastIndexOf(':');
            if (colon >= 0 && h.indexOf(':') == colon) h = h.substring(0, colon);
        }
        return h;
    }

    // ------------------------------------------------------------ lifecycle

    @Override
    public void onBackPressed() {
        if (webView.canGoBack()) webView.goBack();
        else super.onBackPressed();
    }

    @Override
    protected void onDestroy() {
        stopServers();
        webView.destroy();
        super.onDestroy();
    }
}
