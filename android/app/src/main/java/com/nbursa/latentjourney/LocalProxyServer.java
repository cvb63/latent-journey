package com.nbursa.latentjourney;

import android.util.Log;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Minimal HTTP/1.1 server bound to 127.0.0.1.
 *
 * Port 5173 ("UI port") mirrors the project's Vite dev-server proxy:
 *   /api/*, /events      -> backend:8080 (Go gateway)
 *   /ml/*                -> backend:8081 (prefix stripped, Python ML service)
 *   /sentience/*         -> backend:8082 (prefix stripped, Rust id-rs service)
 *   everything else      -> bundled UI from assets/www (SPA fallback to index.html)
 *
 * Other ports (8081, 8082, 8084) transparently forward to the same port on the backend host,
 * so the few hard-coded "http://localhost:808x" URLs inside the UI keep working.
 *
 * Serving from http://localhost keeps the page a secure context, so getUserMedia (camera/mic) works.
 */
public class LocalProxyServer {
    /** Opens a bundled file, e.g. "www/index.html"; throws FileNotFoundException if missing. */
    public interface AssetSource { InputStream open(String name) throws IOException; }

    private static final String TAG = "LJProxy";
    public static final int UI_PORT = 5173;

    private final int port;
    private final AssetSource assets;
    private final ExecutorService pool = Executors.newCachedThreadPool();
    private volatile String backendHost;
    private ServerSocket server;

    public LocalProxyServer(int port, AssetSource assets, String backendHost) {
        this.port = port;
        this.assets = assets;
        this.backendHost = backendHost;
    }

    public void setBackendHost(String host) { this.backendHost = host; }

    public void start() throws IOException {
        server = new ServerSocket(port, 50, InetAddress.getByName("127.0.0.1"));
        server.setReuseAddress(true);
        Thread t = new Thread(() -> {
            while (!server.isClosed()) {
                try {
                    Socket s = server.accept();
                    pool.execute(() -> handle(s));
                } catch (IOException e) {
                    if (!server.isClosed()) Log.w(TAG, "accept failed on " + port, e);
                }
            }
        }, "proxy-" + port);
        t.setDaemon(true);
        t.start();
        Log.i(TAG, "listening on 127.0.0.1:" + port);
    }

    public void stop() {
        try { if (server != null) server.close(); } catch (IOException ignored) { }
        pool.shutdownNow();
    }

    // ---------------------------------------------------------------- request handling

    private void handle(Socket socket) {
        try (Socket s = socket) {
            s.setSoTimeout(0);
            InputStream in = new BufferedInputStream(s.getInputStream());
            OutputStream out = s.getOutputStream();

            String requestLine = readLine(in);
            if (requestLine == null || requestLine.isEmpty()) return;
            String[] parts = requestLine.split(" ");
            if (parts.length < 2) return;
            String method = parts[0].toUpperCase(Locale.ROOT);
            String target = parts[1];

            Map<String, String> headers = new LinkedHashMap<>();
            String line;
            while ((line = readLine(in)) != null && !line.isEmpty()) {
                int idx = line.indexOf(':');
                if (idx > 0) headers.put(line.substring(0, idx).trim(), line.substring(idx + 1).trim());
            }
            byte[] body = readBody(in, headers);

            if (method.equals("OPTIONS")) {
                writeCorsPreflight(out, headers);
                return;
            }

            String upstream = resolveUpstream(target);
            if (upstream == null) {
                serveAsset(out, target, method);
            } else {
                proxy(out, method, upstream, headers, body);
            }
        } catch (IOException e) {
            Log.d(TAG, "connection ended: " + e.getMessage());
        } catch (Exception e) {
            Log.e(TAG, "handler error", e);
        }
    }

    /** Returns the upstream URL, or null when the request should be served from bundled assets. */
    private String resolveUpstream(String target) {
        String host = backendHost;
        if (port != UI_PORT) return "http://" + host + ":" + port + target;
        if (target.startsWith("/api/") || target.equals("/api") || target.startsWith("/events")) {
            return "http://" + host + ":8080" + target;
        }
        if (target.startsWith("/ml/") || target.equals("/ml")) {
            return "http://" + host + ":8081" + target.substring(3);
        }
        if (target.startsWith("/sentience/") || target.equals("/sentience")) {
            return "http://" + host + ":8082" + target.substring("/sentience".length());
        }
        return null;
    }

    private void proxy(OutputStream out, String method, String upstream,
                       Map<String, String> reqHeaders, byte[] body) throws IOException {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(upstream).openConnection();
            conn.setRequestMethod(method);
            conn.setConnectTimeout(10_000);
            conn.setReadTimeout(0); // SSE + long LLM calls
            conn.setInstanceFollowRedirects(false);
            conn.setUseCaches(false);
            for (Map.Entry<String, String> h : reqHeaders.entrySet()) {
                String k = h.getKey().toLowerCase(Locale.ROOT);
                if (k.equals("host") || k.equals("connection") || k.equals("content-length")
                        || k.equals("accept-encoding") || k.equals("origin") || k.equals("referer")
                        || k.equals("transfer-encoding")) continue;
                conn.setRequestProperty(h.getKey(), h.getValue());
            }
            if (body.length > 0 && !method.equals("GET") && !method.equals("HEAD")) {
                conn.setDoOutput(true);
                conn.setFixedLengthStreamingMode(body.length);
                try (OutputStream os = conn.getOutputStream()) { os.write(body); }
            }

            int code = conn.getResponseCode();
            String msg = conn.getResponseMessage();
            StringBuilder sb = new StringBuilder();
            sb.append("HTTP/1.1 ").append(code).append(' ').append(msg == null ? "" : msg).append("\r\n");
            boolean hasCors = false;
            for (Map.Entry<String, List<String>> h : conn.getHeaderFields().entrySet()) {
                if (h.getKey() == null) continue;
                String k = h.getKey().toLowerCase(Locale.ROOT);
                if (k.equals("transfer-encoding") || k.equals("content-length") || k.equals("connection")
                        || k.equals("content-encoding") || k.equals("keep-alive")) continue;
                if (k.startsWith("access-control-")) {
                    if (!k.equals("access-control-allow-origin")) continue;
                    hasCors = true;
                }
                for (String v : h.getValue()) sb.append(h.getKey()).append(": ").append(v).append("\r\n");
            }
            if (!hasCors) sb.append("Access-Control-Allow-Origin: *\r\n");
            sb.append("Cache-Control: no-cache\r\nConnection: close\r\n\r\n");
            out.write(sb.toString().getBytes(StandardCharsets.UTF_8));
            out.flush();

            InputStream up = code >= 400 ? conn.getErrorStream() : conn.getInputStream();
            if (up != null && !method.equals("HEAD")) {
                byte[] buf = new byte[8192];
                int n;
                while ((n = up.read(buf)) != -1) {
                    out.write(buf, 0, n);
                    out.flush(); // keep Server-Sent Events streaming in real time
                }
                up.close();
            }
        } catch (IOException e) {
            Log.w(TAG, "upstream failed: " + upstream + " -> " + e.getMessage());
            String err = "{\"error\":\"backend unreachable\",\"upstream\":\"" + upstream
                    + "\",\"detail\":\"" + String.valueOf(e.getMessage()).replace("\"", "'") + "\"}";
            writeSimple(out, 502, "Bad Gateway", "application/json", err.getBytes(StandardCharsets.UTF_8));
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    private void serveAsset(OutputStream out, String target, String method) throws IOException {
        String path = target;
        int q = path.indexOf('?');
        if (q >= 0) path = path.substring(0, q);
        int hash = path.indexOf('#');
        if (hash >= 0) path = path.substring(0, hash);
        if (path.isEmpty() || path.equals("/")) path = "/index.html";
        if (path.contains("..")) { writeSimple(out, 403, "Forbidden", "text/plain", "forbidden".getBytes()); return; }

        byte[] data;
        String servedPath = path;
        try {
            data = readAsset("www" + path);
        } catch (FileNotFoundException e) {
            // SPA client-side routes (e.g. /latent-space) fall back to index.html
            String last = path.substring(path.lastIndexOf('/') + 1);
            if (last.contains(".")) {
                writeSimple(out, 404, "Not Found", "text/plain", ("not found: " + path).getBytes());
                return;
            }
            servedPath = "/index.html";
            data = readAsset("www/index.html");
        }
        String headers = "HTTP/1.1 200 OK\r\nContent-Type: " + mimeType(servedPath)
                + "\r\nContent-Length: " + data.length
                + "\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        out.write(headers.getBytes(StandardCharsets.UTF_8));
        if (!method.equals("HEAD")) out.write(data);
        out.flush();
    }

    private byte[] readAsset(String name) throws IOException {
        try (InputStream is = assets.open(name)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[16384];
            int n;
            while ((n = is.read(buf)) != -1) bos.write(buf, 0, n);
            return bos.toByteArray();
        }
    }

    // ---------------------------------------------------------------- helpers

    private static void writeCorsPreflight(OutputStream out, Map<String, String> headers) throws IOException {
        String reqHeaders = null;
        for (Map.Entry<String, String> h : headers.entrySet()) {
            if (h.getKey().equalsIgnoreCase("Access-Control-Request-Headers")) reqHeaders = h.getValue();
        }
        String resp = "HTTP/1.1 204 No Content\r\n"
                + "Access-Control-Allow-Origin: *\r\n"
                + "Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS\r\n"
                + "Access-Control-Allow-Headers: " + (reqHeaders != null ? reqHeaders : "*") + "\r\n"
                + "Access-Control-Max-Age: 600\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        out.write(resp.getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    private static void writeSimple(OutputStream out, int code, String msg, String type, byte[] body) throws IOException {
        String h = "HTTP/1.1 " + code + " " + msg + "\r\nContent-Type: " + type
                + "\r\nContent-Length: " + body.length
                + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        out.write(h.getBytes(StandardCharsets.UTF_8));
        out.write(body);
        out.flush();
    }

    private static byte[] readBody(InputStream in, Map<String, String> headers) throws IOException {
        String cl = null, te = null;
        for (Map.Entry<String, String> h : headers.entrySet()) {
            if (h.getKey().equalsIgnoreCase("Content-Length")) cl = h.getValue();
            if (h.getKey().equalsIgnoreCase("Transfer-Encoding")) te = h.getValue();
        }
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        if (cl != null) {
            int remaining = Integer.parseInt(cl.trim());
            byte[] buf = new byte[16384];
            while (remaining > 0) {
                int n = in.read(buf, 0, Math.min(buf.length, remaining));
                if (n == -1) break;
                bos.write(buf, 0, n);
                remaining -= n;
            }
        } else if (te != null && te.toLowerCase(Locale.ROOT).contains("chunked")) {
            while (true) {
                String sizeLine = readLine(in);
                if (sizeLine == null) break;
                int semi = sizeLine.indexOf(';');
                int size = Integer.parseInt((semi >= 0 ? sizeLine.substring(0, semi) : sizeLine).trim(), 16);
                if (size == 0) { readLine(in); break; }
                for (int i = 0; i < size; i++) {
                    int b = in.read();
                    if (b == -1) return bos.toByteArray();
                    bos.write(b);
                }
                readLine(in);
            }
        }
        return bos.toByteArray();
    }

    private static String readLine(InputStream in) throws IOException {
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        int b;
        while ((b = in.read()) != -1) {
            if (b == '\n') break;
            if (b != '\r') bos.write(b);
        }
        if (b == -1 && bos.size() == 0) return null;
        return bos.toString("UTF-8");
    }

    private static String mimeType(String path) {
        String p = path.toLowerCase(Locale.ROOT);
        if (p.endsWith(".html")) return "text/html; charset=utf-8";
        if (p.endsWith(".js") || p.endsWith(".mjs")) return "application/javascript; charset=utf-8";
        if (p.endsWith(".css")) return "text/css; charset=utf-8";
        if (p.endsWith(".json")) return "application/json";
        if (p.endsWith(".svg")) return "image/svg+xml";
        if (p.endsWith(".png")) return "image/png";
        if (p.endsWith(".jpg") || p.endsWith(".jpeg")) return "image/jpeg";
        if (p.endsWith(".ico")) return "image/x-icon";
        if (p.endsWith(".woff2")) return "font/woff2";
        if (p.endsWith(".woff")) return "font/woff";
        if (p.endsWith(".wasm")) return "application/wasm";
        return "application/octet-stream";
    }
}
