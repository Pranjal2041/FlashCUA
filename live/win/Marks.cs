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
        [DllImport("user32.dll")] static extern bool SetWindowDisplayAffinity(IntPtr h, uint mode);
        Window window;
        Canvas canvas;
        public bool Visible { get { return window != null && window.IsVisible; } }

        bool Ensure(double left, double top, double width, double height) {
            if (window == null) {
                canvas = new Canvas { Background = Brushes.Transparent };
                window = new Window {
                    Content = canvas, Background = Brushes.Transparent, AllowsTransparency = true,
                    ShowActivated = false, WindowStyle = WindowStyle.None, Topmost = true,
                    ResizeMode = ResizeMode.NoResize, ShowInTaskbar = false, IsHitTestVisible = false
                };
                IntPtr h = new WindowInteropHelper(window).EnsureHandle();
                SetWindowLong(h, -20, GetWindowLong(h, -20) | 0x080000A0); // NOACTIVATE, TOOLWINDOW, TRANSPARENT
                if (!SetWindowDisplayAffinity(h, 0x11)) { Close(); return false; }
            }
            var handle = new WindowInteropHelper(window).Handle;
            var transform = HwndSource.FromHwnd(handle).CompositionTarget.TransformFromDevice;
            window.Left = left * transform.M11; window.Top = top * transform.M22;
            window.Width = width * transform.M11; window.Height = height * transform.M22;
            window.Show();
            return true;
        }

        public void Draw(Dictionary<string, object> d) {
            string kind = (string)d["name"];
            if (kind == "clear") { Clear(); return; }
            var b = (IList)d["box"];
            if (!Ensure((int)b[0], (int)b[1], (int)b[2], (int)b[3])) return;
            var v = (IList)d["points"];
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
                    shape = v.Count < 4 ? new EllipseGeometry(new Point(x, y), 14, 14) :
                        new EllipseGeometry(new Rect(new Point(x,y), new Point(u,w)));
                }
                var layer = new Canvas { Width = window.Width, Height = window.Height };
                foreach (int weight in new [] {7, 4}) layer.Children.Add(new Path {
                    Data = shape, Stroke = weight == 7 ? Brushes.White : Brushes.OrangeRed,
                    StrokeThickness = weight, StrokeStartLineCap = PenLineCap.Round, StrokeEndLineCap = PenLineCap.Round });
                item = layer;
            }
            canvas.Children.Add(item);
            if (kind == "note") return;
            var expiry = new DispatcherTimer { Interval = TimeSpan.FromSeconds(kind == "click" ? .45 : 5) };
            expiry.Tick += delegate {
                expiry.Stop();
                canvas.Children.Remove(item);
                if (canvas.Children.Count == 0 && window != null) window.Hide();
            };
            expiry.Start();
        }

        public void Clear() { if (window != null) { canvas.Children.Clear(); window.Hide(); } }
        public void Close() { if (window != null) window.Close(); window = null; }
    }
}
