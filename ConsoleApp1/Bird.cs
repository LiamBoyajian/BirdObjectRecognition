using SkiaSharp;

namespace ConsoleApp1;

public class Bird(string name, float certainty, DateTime dateTime, SKRectI bounds)
{
    public DateTime DateTime = dateTime;
    
    public string Name = name;
    public float Certainty = certainty;
    public float MissedFrames = 0;
    
    public SKRectI Bounds = bounds;

    public override string ToString()
    {
        return $"{Name},{Certainty},{DateTime}";
    }

    public void MissedFrame()
    {
        ++MissedFrames;
    }
}