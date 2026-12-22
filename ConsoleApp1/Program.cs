using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using OpenCvSharp;
using YoloDotNet;
using YoloDotNet.Enums;
//using YoloDotNet.ExecutionProvider.Cuda;
using YoloDotNet.Models;
using SkiaSharp;
using YoloDotNet.ExecutionProvider.CoreML;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;


class Program
{
    private static readonly string JsonPath = Path.Combine(AppContext.BaseDirectory, "Data", "bird-classifier", "config.json");
    private static readonly string PreprocessorPath = Path.Combine(AppContext.BaseDirectory, "Data", "bird-classifier", "preprocessor_config.json");
    private static readonly string ModelPath = Path.Combine(AppContext.BaseDirectory, "Data", "bird-classifier", "onnx", "model.onnx");
    private static readonly string YoloModelPath = Path.Combine(AppContext.BaseDirectory, "Data", "onnx", "yolo11n.onnx");
    
    private static Dictionary<int, string> IdLookup;
    private static float[] MeanRgb; //rgb mean values from JSON
    private static float[] StdDev; //standard deviantion from JSON
    
    private static readonly float BIRD_CONFIDENCE_THRESHOLD = .25f; //min confidence to identify object
    private static readonly float BIRD_IOU_THRESHOLD = .45f; //threshold to combine intersecting identifiers
    private static readonly float SHAPE_BOX_PADDING = 1.15f;
    
    /**
     * <summary>
     * loads ids and labels from JSON file into dictionary.
     * </summary>
     * <param name="path">path to target JSON file. must contain "id2label" property. </param>
     * <returns>A dictionary mapping int ids to label strings</returns>
     * <exception cref=""></exception>
     */
    public static Dictionary<int, string> LoadLabels(string path) 
    {
        var result = new Dictionary<int, string>();
        
        // ----- Instantiate ObjectEnumerator From JSON ----- 
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement.ObjectEnumerator enumerator;
        
        try
        {
            enumerator = document.RootElement.GetProperty("id2label").EnumerateObject();
        }
        catch (KeyNotFoundException e)
        {
            throw new KeyNotFoundException("path argument does not contain property=id2label", e);
        }
        
        // ----- Populate Dictionary -----
        while (enumerator.MoveNext())
        {
            var currentId = int.Parse(enumerator.Current.Name);
            var label = enumerator.Current.Value.ToString();
            
            result.Add(currentId, label);
        }
        return result;
    }

    /**
     * populates MeanRgb and StdDev with values from JSON at param=path
     * <param name="path">path to find JSON file at</param>
     */
    public static void PopulateColorPresets(string path)
    {
        // ----- Instantiate ObjectEnumerator From JSON ----- 
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        
        var colorMeanEnumerator = document.RootElement.GetProperty("image_mean").EnumerateArray();
        var colorStdEnumerator = document.RootElement.GetProperty("image_std").EnumerateArray();

        MeanRgb =
        [
            .. document.RootElement.GetProperty("image_mean")
                .EnumerateArray()
                .Select(x => x.GetSingle())
        ];
        StdDev =
        [
            .. document.RootElement.GetProperty("image_std")
                .EnumerateArray()
                .Select(x => x.GetSingle())
        ];
    }
        
    public static void Main(string[] args)
    {
        IdLookup = LoadLabels(JsonPath);
        PopulateColorPresets(PreprocessorPath);

        // ----- Instantiate OnnxRuntime Session -----
        using var sessionOptions = new SessionOptions();
        sessionOptions.AppendExecutionProvider_CoreML(CoreMLFlags.COREML_FLAG_USE_NONE);

        using var session = new InferenceSession(ModelPath, sessionOptions);

        // ----- Terminal Input: Request Video File Path -----
        var providedPath = "";
        var validFile = false;
        var isPhoto = true;
        
        while (!validFile)
        {
            Console.Write("Input a video's file path:");
            providedPath = Console.ReadLine()?.Trim() ?? "";
            if (!File.Exists(providedPath))
            {
                Console.WriteLine("Could not find file at path.\n");
            }
            else
            {
                if (providedPath.EndsWith(".mov") || providedPath.EndsWith(".mp4"))
                { //video
                }else if (providedPath.EndsWith(".png") || providedPath.EndsWith(".jpg"))
                { //photo
                    isPhoto = true;
                }
                validFile = true;
            }
            
            
        }
        Console.WriteLine("Valid path input.\n---------------------- \n");
        
        // ----- Open A Terminal Thread -----
        bool running = true;
        var terminal = Task.Run(() =>
        {
            bool inputToTerminal = true;
            while (inputToTerminal)
            {
                Console.Write(">");
                string? input = Console.ReadLine();
                if (input == null) continue;
            
                string[] arg =  input.Split();
                if (arg.Length > 0)
                {
                    switch (arg[0])
                    {
                        case "pause":
                            running = false;
                            break;
                        case "play":
                            running = true;
                            break;
                        case ("exit"):
                            inputToTerminal = false;
                            break;
                        case ("help"):
                            void PrintHelpLine(string commandName, string explaination)
                            {
                                Console.WriteLine(commandName.ToUpper());
                                Console.WriteLine("     " + explaination);
                            }
                            PrintHelpLine("play", "Resume video stream");
                            PrintHelpLine("pause", "Pause video stream");
                            PrintHelpLine("exit", "Exit program");
                            PrintHelpLine("threshold", "Change threshold value for threshold function");
                            break;
                        default:
                            break;
                    }
                }
            
            }
        });
        
        
        // ----- Instantiate Video Pipeline Fields -----
        
        using var capture = isPhoto ? null : new VideoCapture(providedPath);
        
        using var currentFrame = isPhoto ? Cv2.ImRead(providedPath, ImreadModes.Color) : new Mat();

        if (isPhoto && currentFrame.Empty())
        {
            Console.WriteLine("Failed to load image.");
            return;
        }
        
        capture?.Read(currentFrame);
        Cv2.NamedWindow("Current Frame Viewport", WindowFlags.KeepRatio);
        
        using var yolo = new Yolo(new YoloOptions
        {
            ExecutionProvider = new CoreMLExecutionProvider(model: YoloModelPath, adaptive: true)
        });
        
        Console.WriteLine("Opened: " + capture?.IsOpened());
        
        // ----- Video Pipeline -----
        while (capture?.IsOpened() ?? false || isPhoto)
        {
            if (!running)
            {
                Thread.Sleep(50);
                continue;
            }
            if ((!(capture?.Read(currentFrame) ?? false) && !isPhoto) || currentFrame.Empty()) break;
                
            using var displayFrame = currentFrame.Clone();
            // ----- Identify Shape -----
            using var bgraMat = new Mat();
            Cv2.CvtColor(currentFrame, bgraMat, ColorConversionCodes.BGR2BGRA); //convert to containing alpha channel
            
            var imageInfo = new SKImageInfo(bgraMat.Width, bgraMat.Height, SKColorType.Bgra8888, SKAlphaType.Opaque); //settings for reading the image
            using var skImage = SKImage.FromPixelCopy(imageInfo, bgraMat.Data, (int)bgraMat.Step()); //convert image
            
            //create list of bird shapes
            var detections = yolo.RunObjectDetection(skImage, confidence: BIRD_CONFIDENCE_THRESHOLD, BIRD_IOU_THRESHOLD);
            var birds = detections.Where(x => x.Label.Name == "bird").ToList();
            
            // ----- Identify Cropped Shapes -----
            foreach (var bird in birds)
            {
                // ----- Create Boxes Around Shapes -----
                var box = bird.BoundingBox;

                var side = (int)(Math.Max(box.Width, box.Height) * SHAPE_BOX_PADDING);
                int centerX = box.Left + box.Width / 2;
                int centerY = box.Top + box.Height / 2;

                //clamp square bounds within frame
                int xBox = Math.Clamp(centerX - side / 2, 0, currentFrame.Width - 1);
                int yBox = Math.Clamp(centerY - side / 2, 0, currentFrame.Height - 1);
                int wBox = Math.Min(side, currentFrame.Width - xBox);
                int hBox = Math.Min(side, currentFrame.Height - yBox);
                
                var cropRect = new Rect(xBox, yBox, wBox, hBox);
                
                // ----- Modify Image -----
                using var clonedFrame = new Mat(currentFrame, cropRect).Clone();

                Cv2.Resize(clonedFrame, clonedFrame, new Size(260, 260), interpolation: InterpolationFlags.Area);
                Cv2.CvtColor(clonedFrame, clonedFrame, ColorConversionCodes.BGR2RGB);

                // ----- Flip Pixel Color Order-----
                var tensor = new DenseTensor<float>([1, 3, 260, 260]);

                for (var y = 0; y < clonedFrame.Height; y++)
                {
                    for (var x = 0; x < clonedFrame.Width; x++)
                    {
                        Vec3b pixel = clonedFrame.At<Vec3b>(y, x);

                        var r = (pixel.Item0 / 255.0f - MeanRgb[0]) / StdDev[0];
                        var g = (pixel.Item1 / 255.0f - MeanRgb[1]) / StdDev[1];
                        var b = (pixel.Item2 / 255.0f - MeanRgb[2]) / StdDev[2];

                        tensor[0, 0, y, x] = r;
                        tensor[0, 1, y, x] = g;
                        tensor[0, 2, y, x] = b;
                    }
                }

                // ----- Run Inference -----
                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("pixel_values", tensor)
                };

                using var results = session.Run(inputs);
                float[] logits = results.First().AsEnumerable<float>().ToArray();

                // ----- Interpret Results -----
                var maxLogit = logits.Max();

                // get confidence weights:
                List<(string, float)> labelAndConfidence =
                [
                    .. logits.Select((val, idx)
                        => (Label: IdLookup[idx], Confidence: (float)Math.Exp(val - maxLogit)))
                ];

                // get percent confidence
                var sum = labelAndConfidence.Select(x => x.Item2).Sum();
                labelAndConfidence = [.. labelAndConfidence.Select(x => (x.Item1, x.Item2 / sum))];

                // sort results
                labelAndConfidence = [.. labelAndConfidence.OrderByDescending(x => x.Item2)];
                labelAndConfidence = [.. labelAndConfidence.Take(3)];

                // print results
                if (labelAndConfidence.First().Item2 >= .30)
                {
                    Console.Write("\nFrame: ");
                    foreach (var item in labelAndConfidence)
                    {
                        Console.Write($"{item.Item1} {(item.Item2  < .01f ? "<1%" : $"{item.Item2:P1}")} ");
                    }
                }
                
                // ----- Markup Frame -----
                var top = labelAndConfidence[0];
                string text = $"{top.Item1} {top.Item2:P1}";
                
                var drawRect = new Rect(box.Left, box.Top, box.Width, box.Height);
                Cv2.Rectangle(displayFrame, drawRect, Scalar.LimeGreen, 2);
                Cv2.PutText(
                    displayFrame,
                    text,
                    new Point(drawRect.X, Math.Max(drawRect.Y - 10, 20)),
                    HersheyFonts.HersheySimplex,
                    .7,
                    Scalar.LimeGreen, 
                    2
                );
                
            }
            
            // ----- Display Frames -----
            Cv2.ImShow("Current Frame Viewport", displayFrame);
            
            // ----- Terminal Options -----
            var waitKey = Cv2.WaitKey(50);
            if (!running)
            {
                if (waitKey == 27) break;
            }
        }
        
        // ----- Dispose Resources -----
        Cv2.DestroyAllWindows();
    }
}