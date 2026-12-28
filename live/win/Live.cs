// Windows counterpart of live/mac/Sources/Live/App.swift. Only this process
// owns the UI. The parent owns the Live link, input, Esc and local services.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Threading;
using ShapePath = System.Windows.Shapes.Path;

namespace FlashCUA {
    internal sealed class Live {
        [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
        [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr window);
        [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr window);
        [DllImport("user32.dll")] static extern IntPtr FindWindow(string cls, string name);
        [DllImport("user32.dll")] static extern bool PostMessage(IntPtr hwnd, int msg, IntPtr w, IntPtr l);
        [DllImport("user32.dll")] static extern int GetWindowLong(IntPtr h, int key);
        [DllImport("user32.dll")] static extern int SetWindowLong(IntPtr h, int key, int value);
        const int FocusMessage = 0x8001, PassClickMessage = 0x8002;
        readonly JavaScriptSerializer json = new JavaScriptSerializer();
        readonly Window window;
        readonly FrameworkElement pill, ring, chip, hint;
        readonly Button stop, close, mic, dismiss;
        readonly ShapePath resultIcon, microphone;
        readonly TextBox input, message;
        readonly DispatcherTimer fade = new DispatcherTimer();
        readonly DispatcherTimer restoreClicks = new DispatcherTimer();
        readonly Speech speech;
        readonly Marks marks = new Marks();
        readonly MenuItem pause = new MenuItem { Header = "Pause" };
        readonly MenuItem report = new MenuItem { Header = "View report", IsEnabled = false };
        readonly MenuItem save = new MenuItem { Header = "Save screenshots", IsCheckable = true };
        readonly MenuItem screens = new MenuItem { Header = "Screen" };
        readonly MenuItem clear = new MenuItem { Header = "Clear marks" };
        IntPtr hwnd, previous;
        double anchorX, anchorY;
        bool working, paused = true, loading, failed, listening;
        int screen = 1, serial;
        string startup = "";
        T Part<T>(string id) { return (T)window.FindName(id); }

        [STAThread]
        static void Main() {
            Console.InputEncoding = new UTF8Encoding(false);
            Console.OutputEncoding = new UTF8Encoding(false);
            bool first;
            using (var singleton = new Mutex(true, @"Local\FlashCUA.Live.Panel", out first)) {
                if (!first) {
                    IntPtr app = FindWindow(null, "FlashCUA Live");
                    if (app != IntPtr.Zero) {
                        SetForegroundWindow(app);
                        PostMessage(app, FocusMessage, IntPtr.Zero, IntPtr.Zero);
                    }
                    return;
                }
                var application = new Application { ShutdownMode = ShutdownMode.OnMainWindowClose };
                var live = new Live();
                application.Run(live.window);
            }
        }

        Live() {
            previous = GetForegroundWindow();
            using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("Pill.xaml"))
                window = (Window)XamlReader.Load(s);
            pill = Part<FrameworkElement>("Pill");
            ring = Part<FrameworkElement>("FocusRing");
            chip = Part<FrameworkElement>("Chip");
            hint = Part<FrameworkElement>("Hint");
            input = Part<TextBox>("Instruction");
            message = Part<TextBox>("Message");
            close = Part<Button>("Close");
            stop = Part<Button>("Stop");
            mic = Part<Button>("Mic");
            dismiss = Part<Button>("Dismiss");
            microphone = Part<ShapePath>("Microphone");
            resultIcon = Part<ShapePath>("ResultIcon");
            speech = new Speech(window.Dispatcher, Say, VoiceState, level => {
                var dot = Part<FrameworkElement>("Level");
                dot.Height = dot.Width = Math.Min(26, 14 + level * 0.25);
            });
            window.SourceInitialized += delegate {
                hwnd = new WindowInteropHelper(window).Handle;
                HwndSource.FromHwnd(hwnd).AddHook(Hook);
                marks.Prepare();
                Home();
                Send(new { kind = "open", hwnd = hwnd.ToInt64() });
                new Thread(Read) { IsBackground = true, Name = "Live events" }.Start();
            };
            window.Closed += delegate { speech.Off(); marks.Close(); };
            window.SizeChanged += delegate { Place(); };
            window.PreviewKeyDown += KeyDown;
            window.Deactivated += delegate {
                FocusManager.SetFocusedElement(window, null);
                Resize();
            };
            window.Activated += delegate { Resize(); };
            window.MouseEnter += delegate { Hover(true); };
            window.MouseLeave += delegate { Hover(false); };
            input.TextChanged += delegate {
                hint.Visibility = input.Text.Length == 0 ? Visibility.Visible : Visibility.Collapsed;
                Resize();
            };
            input.IsKeyboardFocusedChanged += delegate { Resize(); };
            pill.MouseLeftButtonDown += Drag;
            stop.Click += delegate { Stop(); };
            close.Click += delegate { if (paused) window.Close(); else Pause(); };
            mic.Click += delegate {
                GiveBack();
                if (listening) speech.Off();
                else { paused = false; State(); speech.On(); }
            };
            fade.Tick += delegate { Chip(""); };
            restoreClicks.Tick += delegate { PassClick(false); };
            dismiss.Click += delegate { Chip(""); GiveBack(); };
            Context();
        }

        void Send(object data) {
            try { Console.WriteLine(json.Serialize(data)); }
            catch (IOException) { window.Close(); }
        }

        void Read() {
            // The two anonymous pipes have one owner each. Never parse stdout
            // from a server or evaluate peer-supplied code in the UI.
            try {
                string line;
                var decoder = new JavaScriptSerializer();
                while ((line = Console.ReadLine()) != null) {
                    var data = decoder.Deserialize<Dictionary<string, object>>(line);
                    window.Dispatcher.BeginInvoke(new Action(() => Update(data)));
                }
            } catch (IOException) { }
            finally { window.Dispatcher.BeginInvoke(new Action(window.Close)); }
        }

        IntPtr Hook(IntPtr h, int msg, IntPtr w, IntPtr l, ref bool handled) {
            if (msg == 0x21) Remember(GetForegroundWindow()); // WM_MOUSEACTIVATE
            if (msg == 6 && (w.ToInt64() & 0xffff) != 0) Remember(l); // WM_ACTIVATE
            if (msg == 0x7e) { // WM_DISPLAYCHANGE
                window.Dispatcher.BeginInvoke(new Action(() => {
                    if (working || !paused) Pause();
                    Home();
                    Send(new { kind = "screens" });
                }));
            }
            if (msg == FocusMessage) {
                window.WindowState = WindowState.Normal;
                Home(); window.Activate(); input.Focus(); handled = true;
            }
            if (msg == PassClickMessage) {
                PassClick(working && w != IntPtr.Zero, w.ToInt64() == 2);
                handled = true;
                return new IntPtr(1);
            }
            return IntPtr.Zero;
        }
        // WPF's transparent window is layered. Change hit testing for a model
        // click under it, without moving it or affecting what the user sees.
        void PassClick(bool pass, bool pen = false) {
            const int ExStyle = -20, Transparent = 0x20;
            restoreClicks.Stop();
            int style = GetWindowLong(hwnd, ExStyle);
            int next = pass ? style | Transparent : style & ~Transparent;
            if (next != style) SetWindowLong(hwnd, ExStyle, next);
            if (pass) {
                // A pen tap is delivered after the injecting call returns.
                // Mouse input resets on button-up, with a safety timeout.
                restoreClicks.Interval = TimeSpan.FromMilliseconds(pen ? 80 : 250);
                restoreClicks.Start();
            }
        }
        void Remember(IntPtr w) {
            if (w != IntPtr.Zero && w != hwnd && IsWindowVisible(w)) previous = w;
        }
        bool GiveBack() {
            if (GetForegroundWindow() != hwnd) return true;
            Keyboard.ClearFocus();
            if (previous != IntPtr.Zero && IsWindowVisible(previous)) SetForegroundWindow(previous);
            Resize();
            return GetForegroundWindow() != hwnd;
        }
        void Home() {
            Rect area = SystemParameters.WorkArea;
            anchorX = area.Left + area.Width / 2;
            anchorY = area.Top;
            Place();
        }
        void Place() {
            window.Left = Math.Round(anchorX - window.ActualWidth / 2);
            window.Top = Math.Round(anchorY);
        }
        void Drag(object sender, MouseButtonEventArgs e) {
            if (e.Handled || e.LeftButton != MouseButtonState.Pressed) return;
            Point before = new Point(window.Left, window.Top);
            window.DragMove();
            anchorX = window.Left + window.ActualWidth / 2;
            anchorY = window.Top;
            if ((new Point(window.Left, window.Top) - before).Length < 3) input.Focus();
        }
        static void Animate(FrameworkElement part, DependencyProperty property, double value) {
            var a = new DoubleAnimation(value, TimeSpan.FromMilliseconds(135)) {
                EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
            };
            part.BeginAnimation(property, a);
        }
        void Hover(bool over) {
            close.IsHitTestVisible = over;
            Animate(close, UIElement.OpacityProperty, over ? 1 : 0);
        }
        void Resize() {
            bool editing = window.IsActive && input.IsKeyboardFocused;
            double width = editing || input.Text.Length > 0 ? 430 : 250;
            Animate(pill, FrameworkElement.WidthProperty, width);
            Animate(ring, UIElement.OpacityProperty, editing ? 1 : 0);
        }
        void KeyDown(object sender, KeyEventArgs e) {
            if (e.Key == Key.Escape) {
                e.Handled = true;
                if (working || listening) Stop();
                else { Chip(""); GiveBack(); }
            } else if (e.Key == Key.Enter && input.IsKeyboardFocused &&
                       (Keyboard.Modifiers & ModifierKeys.Shift) == 0) {
                e.Handled = true;
                if (!e.IsRepeat && Say(input.Text)) input.Clear();
            }
        }

        bool Say(string text) {
            text = text.Trim();
            if (text.Length == 0 || failed) return false;
            if (!GiveBack()) {
                Chip("Select the app you want to control, then try again.", "error");
                return false;
            }
            paused = false;
            working = true;
            State();
            Chip(loading ? startup + "\n" + text : text);
            Send(new { kind = "say", text, serial = ++serial, screen, save = save.IsChecked });
            return true;
        }
        void Stop() {
            speech.Off();
            Send(new { kind = "stop", serial = ++serial });
            marks.Clear();
            Chip("Stopped", "", 3);
        }
        void Pause() {
            paused = true;
            speech.Off();
            Send(new { kind = "pause", serial = ++serial });
            marks.Clear();
            State();
            Chip("Paused", "", 3);
            GiveBack();
        }
        void State() {
            string action = paused ? "Quit Live" : "Pause";
            close.ToolTip = action;
            AutomationProperties.SetName(close, action);
            pause.IsEnabled = !paused;
            save.IsEnabled = screens.IsEnabled = !working;
            stop.Visibility = working ? Visibility.Visible : Visibility.Collapsed;
            if (!working) PassClick(false);
        }
        void VoiceState(bool on, string problem) {
            listening = on;
            mic.ToolTip = on ? "Stop listening" : "Talk";
            AutomationProperties.SetName(mic, (string)mic.ToolTip);
            microphone.Fill = on ? Brushes.White : Brushes.Transparent;
            Part<FrameworkElement>("Level").Visibility = on ? Visibility.Visible : Visibility.Collapsed;
            if (problem != null) Chip(problem, "error", 8);
            else if (!working) Chip(on ? "Listening…" : "", "", 3);
        }
        void Chip(string text, string mode = "", int seconds = 0) {
            fade.Stop();
            if (String.IsNullOrWhiteSpace(text)) {
                chip.Visibility = Visibility.Collapsed;
                message.Clear();
                return;
            }
            bool bad = mode == "error", result = bad || mode == "result";
            message.Text = text;
            message.MaxLines = result ? 14 : 4;
            message.MaxWidth = result ? 330 : 350;
            message.FontSize = result ? 13 : 12;
            message.Foreground = bad ? Brushes.PeachPuff : Brushes.WhiteSmoke;
            message.IsHitTestVisible = result;
            message.TextAlignment = result ? TextAlignment.Left : TextAlignment.Center;
            message.ScrollToHome();
            dismiss.Visibility = resultIcon.Visibility = result ? Visibility.Visible : Visibility.Collapsed;
            if (result) {
                resultIcon.Data = Geometry.Parse(bad
                    ? "F0 M8,0 A8,8 0 1 1 7.99,0 Z M7,3 L9,3 L9,9 L7,9 Z M7,11 L9,11 L9,13 L7,13 Z"
                    : "F0 M8,0 A8,8 0 1 1 7.99,0 Z M3,8 L4.4,6.6 L7,9.2 L11.7,4.5 L13,5.9 L7,12 Z");
                resultIcon.Fill = bad ? Brushes.Orange : Brushes.LightGreen;
            }
            chip.Visibility = Visibility.Visible;
            if (seconds != 0) { fade.Interval = TimeSpan.FromSeconds(seconds); fade.Start(); }
        }

        void Context() {
            var menu = new ContextMenu();
            pause.Click += delegate { Pause(); };
            report.Click += delegate { Send(new { kind = "report" }); };
            clear.Click += delegate { marks.Clear(); };
            var home = new MenuItem { Header = "Center at top" };
            home.Click += delegate { Home(); };
            var quit = new MenuItem { Header = "Quit Live" };
            quit.Click += delegate { window.Close(); };
            foreach (var entry in new object[] { pause, clear, home, screens, save, report, new Separator(), quit })
                menu.Items.Add(entry);
            menu.Opened += delegate { clear.IsEnabled = marks.Visible; };
            window.ContextMenu = menu;
            input.ContextMenu = menu;
            pause.IsEnabled = false;
        }
        void Screens(IList names, int selected) {
            screen = selected;
            screens.Items.Clear();
            for (int i = 0; i < names.Count; i++) {
                int choice = i + 1;
                var item = new MenuItem { Header = names[i], IsChecked = choice == selected };
                item.Click += delegate {
                    if (working || choice == screen) return;
                    Pause();
                    screen = choice;
                    foreach (MenuItem other in screens.Items) other.IsChecked = other == item;
                };
                screens.Items.Add(item);
            }
            screens.Visibility = names.Count < 2 ? Visibility.Collapsed : Visibility.Visible;
        }
        void Update(Dictionary<string, object> d) {
            string kind = (string)d["kind"];
            if (d.ContainsKey("serial") && (int)d["serial"] < serial) return;
            string text = d.ContainsKey("text") ? (string)d["text"] : "";
            switch (kind) {
                case "screens": Screens((IList)d["screens"], (int)d["selected"]); break;
                case "loading":
                    loading = true;
                    startup = text;
                    if (!working && !listening) Chip(text);
                    break;
                case "ready":
                    loading = false;
                    if (!working && !listening) Chip("");
                    break;
                case "working":
                    Chip(text);
                    break;
                case "draw":
                    marks.Draw(d);
                    break;
                case "report":
                    report.IsEnabled = true;
                    break;
                case "failure":
                    failed = true;
                    paused = true;
                    loading = false;
                    input.IsReadOnly = true;
                    mic.IsEnabled = false;
                    goto case "error";
                case "error":
                    speech.Off();
                    working = false;
                    State();
                    Chip(text, "error", failed ? 0 : 20);
                    break;
                case "stopped":
                    speech.Off();
                    working = false;
                    marks.Clear();
                    State();
                    Chip(paused ? "Paused" : "Stopped", "", 3);
                    break;
                case "result":
                    working = false;
                    State();
                    Chip(text, "result", 20);
                    break;
            }
        }
    }
}
