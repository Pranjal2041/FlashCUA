using System;
using System.Collections;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;

namespace FlashCUA {
    // Nonactivating, click-through annotation surface on the selected monitor.
    internal sealed class Marks {
        [DllImport("user32.dll")] static extern int GetWindowLong(IntPtr h, int key);
        [DllImport("user32.dll")] static extern int SetWindowLong(IntPtr h, int key, int value);
        Window window;
        Canvas canvas;
        const double Radius = 14, HalfSize = Radius + 5;
        static readonly TimeSpan TapDuration = TimeSpan.FromSeconds(.45);
        readonly TapRing[] taps = new TapRing[3];
        public bool Visible {
            get { return window != null && (window.IsVisible || Array.Exists(taps, tap => tap.Active)); }
        }

        // A never-shown HWND has no composition surface for WGC to exclude.
        // Create each transparent surface before registering it, without
        // activating the window or putting a mark on the screen.
        static Window Surface(Canvas layer, double size) {
            var w = new Window {
                Content = layer, Background = Brushes.Transparent, AllowsTransparency = true,
                ShowActivated = false, WindowStyle = WindowStyle.None, Topmost = true,
                ResizeMode = ResizeMode.NoResize, ShowInTaskbar = false, IsHitTestVisible = false,
                Left = 0, Top = 0, Width = size, Height = size
            };
            IntPtr h = new WindowInteropHelper(w).EnsureHandle();
            SetWindowLong(h, -20, GetWindowLong(h, -20) | 0x080000A0); // NOACTIVATE, TOOLWINDOW, TRANSPARENT
            w.Show();
            w.Hide();
            return w;
        }

        static void Outline(Canvas layer, Geometry shape) {
            foreach (int weight in new [] {7, 4}) layer.Children.Add(new Path {
                Data = shape, Stroke = weight == 7 ? Brushes.White : Brushes.OrangeRed,
                StrokeThickness = weight, StrokeStartLineCap = PenLineCap.Round, StrokeEndLineCap = PenLineCap.Round });
        }

        // Changing the position and visibility of a layered window while
        // Windows routes a pen press delays delivery, even for a tiny ring.
        // Schedule only the feedback for the next refresh. Input never waits.
        sealed class TapRing {
            readonly Window surface;
            readonly DispatcherTimer timer = new DispatcherTimer();
            Point center;
            public bool Active { get { return timer.IsEnabled; } }

            public TapRing() {
                var layer = new Canvas { Background = Brushes.Transparent };
                surface = Surface(layer, 2 * HalfSize);
                Outline(layer, new EllipseGeometry(new Point(HalfSize, HalfSize), Radius, Radius));
                timer.Tick += delegate {
                    timer.Stop();
                    if (surface.IsVisible) { surface.Hide(); return; }
                    var p = ToDips(surface).Transform(center);
                    surface.Left = p.X - HalfSize;
                    surface.Top = p.Y - HalfSize;
                    surface.Show();
                    timer.Interval = TapDuration;
                    timer.Start();
                };
            }

            public void Show(double x, double y) {
                center = new Point(x, y);
                timer.Interval = TimeSpan.FromMilliseconds(16);
                timer.Start();
            }

            public void Clear() { timer.Stop(); surface.Hide(); }
            public void Close() { timer.Stop(); surface.Close(); }
        }

        public void Prepare() {
            if (window != null) return;
            canvas = new Canvas { Background = Brushes.Transparent };
            window = Surface(canvas, 1);
            // Overlapping taps can share the annotation layer if all rings are busy.
            for (int i = 0; i < taps.Length; i++) taps[i] = new TapRing();
        }

        static Matrix ToDips(Window w) {
            return HwndSource.FromHwnd(new WindowInteropHelper(w).Handle).CompositionTarget.TransformFromDevice;
        }

        public void Draw(Dictionary<string, object> d) {
            string kind = (string)d["name"];
            if (kind == "clear") { Clear(); return; }
            var b = (IList)d["box"];
            var v = (IList)d["points"];
            Prepare();
            var tap = kind == "click" ? Array.Find(taps, t => !t.Active) : null;
            if (tap != null) {
                tap.Show((int)b[0] + Convert.ToDouble(v[0]) * (int)b[2],
                         (int)b[1] + Convert.ToDouble(v[1]) * (int)b[3]);
                return;
            }
            var transform = ToDips(window);
            window.Left = (int)b[0] * transform.M11; window.Top = (int)b[1] * transform.M22;
            window.Width = (int)b[2] * transform.M11; window.Height = (int)b[3] * transform.M22;
            window.Show();
            double x = Convert.ToDouble(v[0]) * window.Width, y = Convert.ToDouble(v[1]) * window.Height;
            FrameworkElement item;
            if (kind == "note") {
                var note = new Border { CornerRadius = new CornerRadius(9), Padding = new Thickness(10, 6, 10, 6),
                    Background = new SolidColorBrush(Color.FromRgb(28, 31, 39)),
                    Child = new TextBlock { Text = (string)d["text"], Foreground = Brushes.White,
                        TextWrapping = TextWrapping.Wrap, FontSize = 15, MaxWidth = 320 } };
                note.Measure(new Size(window.Width, window.Height));
                Canvas.SetLeft(note, Math.Max(0, Math.Min(window.Width - note.DesiredSize.Width, x)));
                Canvas.SetTop(note, Math.Max(0, Math.Min(window.Height - note.DesiredSize.Height, y)));
                item = note;
            } else {
                Geometry shape;
                double u = v.Count < 4 ? x : Convert.ToDouble(v[2]) * window.Width;
                double w = v.Count < 4 ? y : Convert.ToDouble(v[3]) * window.Height;
                if (kind == "arrow") {
                    var tip = new Point(u, w);
                    Vector direction = new Point(x, y) - tip;
                    if (direction.Length < .01) return;
                    direction.Normalize();
                    var side = new Vector(-direction.Y, direction.X);
                    var arrow = new GeometryGroup();
                    arrow.Children.Add(new LineGeometry(new Point(x, y), tip));
                    foreach (int sign in new [] {-1, 1})
                        arrow.Children.Add(new LineGeometry(tip, tip + 15 * direction + sign * 7 * side));
                    shape = arrow;
                } else {
                    shape = v.Count < 4 ? new EllipseGeometry(new Point(x, y), Radius, Radius) :
                        new EllipseGeometry(new Rect(new Point(x,y), new Point(u,w)));
                }
                var layer = new Canvas { Width = window.Width, Height = window.Height };
                Outline(layer, shape);
                item = layer;
            }
            canvas.Children.Add(item);
            if (kind == "note") return;
            var expiry = new DispatcherTimer { Interval = kind == "click" ? TapDuration : TimeSpan.FromSeconds(5) };
            expiry.Tick += delegate {
                expiry.Stop();
                canvas.Children.Remove(item);
                if (canvas.Children.Count == 0 && window != null) window.Hide();
            };
            expiry.Start();
        }

        public void Clear() {
            if (window == null) return;
            foreach (var tap in taps) tap.Clear();
            canvas.Children.Clear();
            window.Hide();
        }

        public void Close() {
            if (window == null) return;
            Clear();
            foreach (var tap in taps) tap.Close();
            window.Close();
            window = null;
        }
    }
}
