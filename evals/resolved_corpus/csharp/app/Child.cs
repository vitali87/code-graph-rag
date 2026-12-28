using Lib;
using System;
using System.Collections.Generic;
namespace App;
public class Child : Parent {
    public override string Label() { return base.Label(); }
    public string Describe(Child arg) { return arg.Label(); }
    public string Another(Other arg) { return arg.Label(); }
    public void Safe() {
        var val = Environment.GetEnvironmentVariable("DISCARDED");
        Console.WriteLine("constant");
    }
    public void Leak() {
        var val = Environment.GetEnvironmentVariable("API");
        Console.WriteLine(val);
    }
}
