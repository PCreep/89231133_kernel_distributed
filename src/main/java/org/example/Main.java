/**
 * THIS TOOK WAY TO LONG TO GET IT TO WORK
 */


package org.example;

import java.awt.*;
import javax.swing.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.io.FilenameFilter;
import javax.imageio.ImageIO;
import java.util.concurrent.*;
import java.lang.management.ManagementFactory;
import com.sun.management.OperatingSystemMXBean;
import mpi.*;

public class Main {

    // —— Hardware info ——
    private final OperatingSystemMXBean osBean = ManagementFactory.getPlatformMXBean(OperatingSystemMXBean.class);
    private final int logicalCores = Runtime.getRuntime().availableProcessors();
    private final long totalPhysicalMemory = osBean.getTotalPhysicalMemorySize();


    private JFrame frame;
    private JFileChooser chooser;
    private JComboBox<String> opBox;
    private File selectedFile;


    private boolean distributedMode;
    private String headlessInput;
    private String headlessOp;


    private static final double[][] K_EDGE = {
            {-1, -1, -1},
            {-1,  8, -1},
            {-1, -1, -1}
    };
    private static final double[][] K_SHARP = {
            { 0, -1,  0},
            {-1,  5, -1},
            { 0, -1,  0}
    };
    private static final double[][] K_BLUR = {
            {1/9.0, 1/9.0, 1/9.0},
            {1/9.0, 1/9.0, 1/9.0},
            {1/9.0, 1/9.0, 1/9.0}
    };

    public static void main(String[] args) throws Exception {
        //rank
        MPI.Init(args);
        Intracomm comm = MPI.COMM_WORLD;
        int rank = comm.Rank();

        boolean distributed = false;
        String input = null, op = null;
        for (String a : args) {
            if (a.equals("--distributed"))       distributed = true;
            else if (a.startsWith("--input="))   input = a.substring(8);
            else if (a.startsWith("--op="))      op    = a.substring(5);
        }

        Main app = new Main();
        app.distributedMode = distributed;
        app.headlessInput   = input;
        app.headlessOp      = op;

        if (distributed) {
            if (input == null || op == null) {
                if (rank == 0) {
                    System.err.println("Usage for distributed:");
                    System.err.println("  --distributed --input=<path> --op=<Edge Detection|Sharpen|Blur>");
                }
                MPI.Finalize();
                return;
            }
            app.runDistributedMode();
            MPI.Finalize();
            return;
        }

        if (rank == 0) {
            SwingUtilities.invokeLater(app::createAndShowGUI);
        } else {
            MPI.Finalize();
        }
    }

    public Main() {
        System.out.println(
                logicalCores + " logical cores, total physical memory: " + (totalPhysicalMemory / 1e9) + " GB"
        );
    }

    private void createAndShowGUI() {
        frame = new JFrame("Kernel Image Processing");
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        frame.setSize(360, 260);

        chooser = new JFileChooser();
        chooser.setFileSelectionMode(JFileChooser.FILES_AND_DIRECTORIES);

        JButton pick = new JButton("Select Image/Folder");
        pick.addActionListener(e -> {
            if (chooser.showOpenDialog(frame) == JFileChooser.APPROVE_OPTION) {
                selectedFile = chooser.getSelectedFile();
                JOptionPane.showMessageDialog(frame, "Selected: " + selectedFile);
            }
        });

        opBox = new JComboBox<>(new String[]{
                "Edge Detection", "Sharpen", "Blur",
                "Mirror Horizontal", "Mirror Vertical"
        });

        JButton go = new JButton("Process");
        go.addActionListener(e -> doGUIProcessing());

        JPanel p = new JPanel(new GridLayout(4, 1, 5, 5));
        p.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));
        p.add(pick);
        p.add(opBox);
        p.add(go);

        frame.getContentPane().add(p);
        frame.setVisible(true);
    }

    private void doGUIProcessing() {
        if (selectedFile == null) {
            JOptionPane.showMessageDialog(
                    frame, "Select image or directory first.",
                    "Error", JOptionPane.ERROR_MESSAGE
            );
            return;
        }
        File outDir = new File(
                selectedFile.isDirectory()
                        ? selectedFile
                        : selectedFile.getParentFile(),
                "processed_images"
        );
        if (!outDir.exists()) outDir.mkdir();

        File[] files;

        if (selectedFile.isDirectory()) {
            File[] images = selectedFile.listFiles(file -> {
                String lower = file.getName().toLowerCase();
                return lower.endsWith(".jpg");
            });
            if (images == null) {
                files = new File[0];
            } else {
                files = images;
            }

        } else {
            files = new File[] { selectedFile };
        }


        if (files == null || files.length == 0) {
            JOptionPane.showMessageDialog(
                    frame, "No images found.",
                    "Error", JOptionPane.ERROR_MESSAGE
            );
            return;
        }

        for (File f : files) {
            processParallel(f, outDir);
        }
        JOptionPane.showMessageDialog(
                frame, "Done. Output in: " + outDir.getAbsolutePath()
        );
    }

    private void processParallel(File inFile, File outDir) {
        try {
            long t0 = System.nanoTime();
            BufferedImage in = ImageIO.read(inFile);
            if (in == null) return;

            String selectedOperator = (String) opBox.getSelectedItem();
            BufferedImage out;
            switch (selectedOperator) {
                case "Edge Detection": out = applyKernel(in, K_EDGE); break;
                case "Sharpen": out = applyKernel(in, K_SHARP); break;
                case "Blur": out = applyKernel(in, K_BLUR); break;
                case "Mirror Horizontal": out = applyMirror(in, true); break;
                case "Mirror Vertical": out = applyMirror(in, false); break;
                default: throw new IllegalArgumentException(selectedOperator);
            }

            File of = new File(outDir, "out_" + inFile.getName());
            ImageIO.write(out, "jpg", of);

            long dt = (System.nanoTime() - t0) / 1_000_000;
            System.out.printf("%s -> %d ms%n", inFile.getName(), dt);
        } catch (Exception ex) {
            ex.printStackTrace();
        }
    }

    private void runDistributedMode() throws Exception {
        Intracomm comm = MPI.COMM_WORLD;
        int rank = comm.Rank();
        int size = comm.Size();

        File in = new File(headlessInput);
        File[] files;

        if (in.isDirectory()) {
            FilenameFilter imageFilter = new FilenameFilter() {
                @Override
                public boolean accept(File dir, String name) {
                    String lowerName = name.toLowerCase();
                    if (lowerName.endsWith(".jpg")) {
                        return true;
                    }  else {
                        return false;
                    }
                }
            };

            files = in.listFiles(imageFilter);

            if (files == null) {
                files = new File[0];
            }
        } else {
            files = new File[1];
            files[0] = in;
        }


        if (files == null || files.length == 0) {
            if (rank == 0) {
                System.err.println("No images for distributed mode.");
            }
            return;
        }

        for (File f : files) {
            processDistributed(f, headlessOp);
        }
    }

    private void processDistributed(File imageFile, String op) throws Exception {
        Intracomm comm = MPI.COMM_WORLD;
        int rank = comm.Rank(), size = comm.Size();

        int[] dims = new int[3];
        int[] pixels = null;
        double[] kflat = null;
        if (rank == 0) {
            BufferedImage img = ImageIO.read(imageFile);
            int w = img.getWidth(), h = img.getHeight();
            double[][] kv = getKernel(op);
            dims[0] = w; dims[1] = h; dims[2] = kv.length;
            pixels = img.getRGB(0, 0, w, h, null, 0, w);

            kflat = new double[dims[2] * dims[2]];
            for (int i = 0; i < dims[2]; i++)
                for (int j = 0; j < dims[2]; j++)
                    kflat[i * dims[2] + j] = kv[i][j];
        }

        comm.Bcast(dims, 0, 3, MPI.INT, 0);
        int w = dims[0], h = dims[1], k = dims[2], off = k / 2;
        if (kflat == null) kflat = new double[k * k];
        comm.Bcast(kflat, 0, k * k, MPI.DOUBLE, 0);
        if (pixels == null) pixels = new int[w * h];
        comm.Bcast(pixels, 0, w * h, MPI.INT, 0);

        int rows = h - 2 * off;
        int per = (rows + size - 1) / size;
        int y0 = off + rank * per;
        int y1 = Math.min(off + (rank + 1) * per, h - off);
        int segH = Math.max(0, y1 - y0);
        int[] seg = new int[segH * w];

        for (int yy = y0; yy < y1; yy++) {
            for (int xx = off; xx < w - off; xx++) {
                double rSum = 0, gSum = 0, bSum = 0;
                for (int i = 0; i < k; i++) {
                    for (int j = 0; j < k; j++) {
                        int px = xx + i - off, py = yy + j - off;
                        int rgb = pixels[py * w + px];
                        rSum += ((rgb >> 16) & 0xFF) * kflat[i * k + j];
                        gSum += ((rgb >> 8) & 0xFF) * kflat[i * k + j];
                        bSum += (rgb & 0xFF) * kflat[i * k + j];
                    }
                }
                int r = correct(rSum), g = correct(gSum), b = correct(bSum);
                seg[(yy - y0) * w + xx] = (r << 16) | (g << 8) | b;
            }
        }

        if (rank == 0) {
            System.arraycopy(seg, 0, pixels, 0, seg.length);
            for (int r = 1; r < size; r++) {
                int start = off + r * per;
                int end = Math.min(off + (r + 1) * per, h - off);
                int len = Math.max(0, end - start) * w;
                int[] buf = new int[len];
                comm.Recv(buf, 0, len, MPI.INT, r, 0);
                System.arraycopy(buf, 0, pixels, (start - off) * w, len);
            }
        } else {
            comm.Send(seg, 0, seg.length, MPI.INT, 0, 0);
        }

        if (rank == 0) {
            BufferedImage out = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
            BufferedImage src = ImageIO.read(imageFile);
            Graphics g = out.getGraphics();
            g.drawImage(src, 0, 0, null);
            out.setRGB(0, off, w, rows, pixels, 0, w);

            File of = new File(imageFile.getParentFile(), "distributed_out_" + imageFile.getName());
            ImageIO.write(out, "jpg", of);
            System.out.println("Saved: " + of);
        }
    }

    private static double[][] getKernel(String op) {
        switch (op) {
            case "Edge Detection": return K_EDGE;
            case "Sharpen": return K_SHARP;
            case "Blur": return K_BLUR;
            default: throw new IllegalArgumentException(op);
        }
    }

    private static BufferedImage applyMirror(BufferedImage img, boolean hor) {
        int w = img.getWidth(), h = img.getHeight();
        BufferedImage out = new BufferedImage(w, h, img.getType());
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                int mx = hor ? w - 1 - x : x;
                int my = hor ? y : h - 1 - y;
                out.setRGB(x, y, img.getRGB(mx, my));
            }
        return out;
    }

    private BufferedImage applyKernel(BufferedImage img, double[][] kernel)
            throws InterruptedException {
        int w = img.getWidth(), h = img.getHeight();
        BufferedImage out = new BufferedImage(w, h, img.getType());
        int k = kernel.length, off = k / 2;
        int rows = h - 2 * off;
        int thr = Math.min(logicalCores, rows);
        long est = (long) w * h * 4L * 2;
        long free = osBean.getFreePhysicalMemorySize();
        if (est > free / 2) thr = Math.max(1, thr / 2);

        ExecutorService ex = Executors.newFixedThreadPool(thr);
        CountDownLatch latch = new CountDownLatch(thr);
        int per = (rows + thr - 1) / thr;

        for (int t = 0; t < thr; t++) {
            final int y0 = off + t * per;
            final int y1 = Math.min(off + (t + 1) * per, h - off);
            ex.submit(() -> {
                for (int y = y0; y < y1; y++) {
                    for (int x = off; x < w - off; x++) {
                        double rSum = 0, gSum = 0, bSum = 0;
                        for (int i = 0; i < k; i++)
                            for (int j = 0; j < k; j++) {
                                int px = x + i - off, py = y + j - off;
                                int rgb = img.getRGB(px, py);
                                rSum += ((rgb >> 16) & 0xFF) * kernel[i][j];
                                gSum += ((rgb >> 8) & 0xFF) * kernel[i][j];
                                bSum += (rgb & 0xFF) * kernel[i][j];
                            }
                        int r = correct(rSum), g = correct(gSum), b = correct(bSum);
                        out.setRGB(x, y, (r << 16) | (g << 8) | b);
                    }
                }
                latch.countDown();
            });
        }

        ex.shutdown();
        latch.await();
        return out;
    }

    private static int correct(double v) {
        int value = (int) Math.round(v);
        if (value < 0) {
            return 0;
        } else if (value > 255) {
            return 255;
        } else {
            return value;
        }
    }
}
