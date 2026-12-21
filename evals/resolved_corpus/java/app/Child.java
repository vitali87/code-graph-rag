package app;
import lib.Parent;
import lib.Other;
import java.util.List;
import java.time.Instant;
public class Child extends Parent {
    @Override
    public String label() { return super.label(); }
    public String describe(Child child) { return child.label(); }
    public String another(Other arg) { return arg.label(2); }
}
